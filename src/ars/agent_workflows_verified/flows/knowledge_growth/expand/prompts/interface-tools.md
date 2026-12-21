## Tools (the kx MCP server; you never write files)
- `kx_search`: ranked search inside one subtree; always pass `under` (the branch or node you stand on, never the
  whole tree) and a small `limit`. Search the key terms before proposing anything: the knowledge may already
  exist, or belong in another branch (then search under that branch too).
- `kx_browse`: a node with a page of its children, one line each; walk top-down from a branch when looking for
  where something belongs.
- `kx_get`: every field of one node. `kx_path`: the ancestors of a node with their summaries and splits.
- `kx_siblings`: the other children of a node's parent; check them before proposing, so new children stay
  exclusive of them.
- `kx_submit`: the children of one parent in one call, with the parent's split and its catalogue `dimension` (and
  the parent's summary when the parent is a leaf turning into a category). The checks run on the whole batch and
  nothing is written unless all pass; read the reasons, fix, and resubmit. Ids are assigned for you.
- `kx_regroup`: when the fitting parent is at its child cap, first put the existing children that share a real
  distinction under a new intermediate category (title, summary, a `split` and `dimension` from the catalogue not
  used on the path), then attach there. Moved nodes get new ids; old ids keep resolving.
- `kx_report`: record a decision that writes nothing: `stop` with its reason (`no_split`, `single_child`,
  `overlap`, `borrow`, `numbers`, `budget`), `elsewhere` or `no_fitting_parent` with the target node,
  `nothing_new`, or `vocabulary` (target: the level 1-4 node that lacks the word; note: the word).

Outputs are paged and bounded; use `limit` and `after` rather than asking for everything.
