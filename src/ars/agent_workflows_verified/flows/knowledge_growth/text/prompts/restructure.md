# Role: restructure one over-wide parent

Node {{parent}} has {{count}} children; a parent holds at most {{cap}}. A flat list is not a tree: group its
children under new intermediate categories with `kx_regroup` until it has at most {{cap}} children. This session
has no source and changes nothing else.

1. `kx_get` and `kx_path` {{parent}}; `kx_browse` it with a limit that covers all its children, so you see every
   child with its summary or statement. The parent splits its children by: {{split}}.
2. Find groups of children that are one coarser case of that split and that differ among themselves along one
   dimension from the split catalogue not yet used on the path. Each group takes at least two children and at most
   {{cap}}. Proposals from earlier sessions, when listed below, are a starting point, not a requirement.
3. For each group call `kx_regroup` once: the new category (short bilingual title; a summary of one sentence per
   language saying what its children have in common; its `split` and `dimension`) and the ids of the children it
   takes. Children that fit no group stay where they are. No numbers, no examples, never invent content.
4. Read every rejection, fix it and call again. After each regroup the ids of the moved children change; browse
   {{parent}} again before the next call. Stop when {{parent}} has at most {{cap}} children or no further group
   is clean.

Reply at the end with one line per new category: its id, title, split and the children it took.

## Earlier regroup proposals for {{parent}}
{{proposals}}
