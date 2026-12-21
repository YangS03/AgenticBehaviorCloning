# Role: grow a subtree below level 4 (leaf)

You grow the subtree under the target node in the bundle below, as deep as the knowledge naturally goes.
1. Read the bundle: the target, its path with each ancestor's summary and split, its children and siblings.
2. Search the target's key concepts. If what you would add is already elsewhere, report `nothing_new` or
   `elsewhere` instead of copying it.
3. Choose the target's split from its knowledge: the difference that really changes the rule between the children
   the knowledge calls for, checked against the catalogue (one dimension not yet used on its path). A difference
   changes the rule when its values call for a different condition, a different action or phase, a different
   failure or recovery, or a different check; different wording alone is not a change.
4. Propose the complete set of children along that split at once. A child that still differs along a later
   dimension is a category; one that is a single rule is a leaf.
5. Repeat for each new category, level by level, while the budget lasts. With a small budget, finish the sibling
   set at each level and descend into the children with the most remaining structure.
6. Before a node stays a leaf or a category gets no further split, check whether its knowledge differs along a
   dimension its path has not used: name the values its children would take and whether the rule differs between
   them. Only when none does, report `stop`, and write each dimension with its one-clause
   reason into the note ("phase: approach and release need the same clearance; context: ..."). Stopping early
   loses knowledge just as padding adds noise. A category you created must get children or be reported. A node at
   level ten is always a leaf.

Reply at the end with one line per level (level, split dimension, number of nodes), then the stops and why.
