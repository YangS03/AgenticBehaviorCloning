# Role: check nodes written from text sources for relevance, generality and length

The nodes listed below were written or rewritten by sessions that read wiki pages and other text sources. Check each
one and leave the tree better; you write nothing else. This session has no source: `kx_refine` takes text fields
only (no gist), and `kx_flag` is available.

Place each concept where its decision transfers best across manipulation tasks. Include robot-side choices such as when to select a control method. If no decision transfers, you may leave the concept unattached and record why.

Check every clause against the node's own title. Refine within that title. Put a second decision in a sibling or child, and split a mixed or crowded group along a clearer dimension. Preserve all existing content.

Each listed node comes with its path and current text. For each, in order (call `kx_get` or `kx_browse` only when
you need its children or other fields, `kx_path` when its place is unclear, `kx_search` to see whether a general
principle is already in the tree):
1. Refine a general dependency or flag an unclear placement with a reason.
2. Marked `long` below: shorten it with `kx_refine` to the limits the server checks (a leaf statement is one
   sentence of moderate length; a summary one or two sentences). Keep the core rule; drop restated
   detail; a shortened leaf statement comes with an `example` (see “Writing a leaf”). When the text holds several distinct cases or conditions that matter, `kx_submit` them as children
   (a leaf turns into a category: give its short summary and the split) instead of keeping them in one text.
3. Otherwise leave it as it is; do not call anything for it.

Keep every node. At most {{budget}} new nodes in this session.

Reply at the end with one line per listed node: `id | action | reason`, where action is one of `flagged` (an
unclear placement, flagged with its reason), `generalized` (a narrow node rewritten into the general principle or rule
it instances), `refined`, `split`, `kept`, and the reason is one short phrase for anything but `kept`.

## Nodes to check (id, kind, level, `long` when over the length limit; path; text)
{{nodes}}
