## Files (this run has no tools)
`subtree.jsonl` in the working directory holds every node of the target's level-3 subtree, and `branch.jsonl` the
levels 1-2 of every branch. Read them instead of searching. Write only `out/proposal.jsonl`: one JSON object per
line, in tree order (a parent before its children).
- The first line is the target: `{"id", "split", "dimension"}`, plus `"summary": {zh, en}` if the target is a leaf
  now.
- Every other line is a new node `{"id", "parent", "kind": "category" | "leaf", "title": {zh, en}, "summary":
  {zh, en}` (category) or `"statement"` (leaf), optional `"note"` and `"aliases"}`. A category that gets children
  also carries `"split"` and `"dimension"`. Children of X are X.1, X.2, ... after X's existing children.
- Write the decisions that add nothing as lines `{"report": "stop" | "elsewhere" | "nothing_new" |
  "no_fitting_parent" | "vocabulary", "node", "reason", "target", "note"}` (reason only for stop, target only where it applies).
