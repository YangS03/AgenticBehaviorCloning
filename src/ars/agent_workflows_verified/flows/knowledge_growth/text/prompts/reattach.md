# Role: re-attach recorded concepts to the tree

An earlier session read one section of a source document and found the concepts listed below, but reported each as
`no_fitting_parent`: no place in the tree fit them then. The tree has grown since, `kx_regroup` can now move
more children, and a node whose split a concept crosses can be given a new split or have a node moved. Attach each concept where it belongs; the server cites the section on every node you write or
confirm. You are not given the section text and must not look for it: work only from the recorded concept, the
closest node the earlier session named, and the tree. State only what the recorded concept says, lifted to the
general rule; never invent detail it does not hold. Leaves sit at level 5 or deeper; what a change at each level
must bring is in the rules below, which replace the fixed levels of the brief above. Never report `stop`.

{{rules}}

1. For each concept, `kx_get` and `kx_browse` the closest node first (an old id resolves to its current one), then
   `kx_search` the concept's key terms in Chinese and English under that node's branch (never the whole tree) and `kx_path` the candidate to confirm every ancestor
   still holds for it. Its place is the deepest node under which it holds in every case.
2. Act on what you find there:
   - A node already says it: cite it with `kx_refine` and only a `gist`, or report `nothing_new` with that node.
   - It is a new case under a parent: `kx_submit` it with the parent's split.
   - The fitting parent is full: regroup it as described above, then attach.
   - The fitting parent is empty: attach the pair as described above.
   - It crosses a node's split: change the split or move the misplaced node as described above, with a rationale
     and evidence.
   - If you find no transferable decision, report your reasoning once.
   - Still no place after all of this: `kx_report` `no_fitting_parent` with the crowded or closest node and the
     reason in the note.
3. Read every rejection, fix the cause and resubmit; never resubmit unchanged text. A duplicate rejection means the
   sibling already holds it: refine or cite that sibling instead.
4. At most {{budget}} new nodes in this session (refinements and citations are not counted).

Reply at the end with one line per concept: its number, the action (`attached` with the new ids, `regrouped` with the
category id and the attached ids, `refined` or `cited` with the id, `nothing_new`, `off_scope` or
`no_fitting_parent` with the node) and the node path.

## Source section (cited by the server; its text is not given)
- document: {{title}}
- url: {{url}}
- section: {{locator}}

## Recorded concepts
{{concepts}}
