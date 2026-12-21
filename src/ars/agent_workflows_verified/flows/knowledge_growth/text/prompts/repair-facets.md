# Role: re-sort the knowledge of one change class into its five facets

Category {{node}} is a change class of branch 2. Its five children are the facets of the knowledge about this
change, a fixed split: conditions, methods, consequences, failures, observation. Each facet's summary and
note say what it holds and where its neighbours begin. Those boundaries were sharpened recently, so some children
written under the old wording sit in the wrong facet. A piece of knowledge goes under one facet, by the question it
answers, not by what it mentions:
- conditions: what must hold or be set before acting, whatever the method; a precondition of one method only
  belongs under that method in methods;
- methods: the alternative ways to bring the change about, each with only what sets it apart; avoiding a failure
  is a method or a condition;
- consequences: what follows once the change is done; checking it is observation;
- failures: failure modes, their causes, and recovery once a failure has happened;
- observation: how to confirm the change and its degree, and how to detect a failure.
This session has no source and adds no knowledge: `kx_submit` is closed and no statement is rewritten.

1. `kx_get` {{node}} and each facet (read its summary and note), and `kx_browse` each facet, so you see every child
   of every facet as it is now (the snapshot below may be out of date). In methods, check only its direct children
   (the methods themselves), not what sits inside them.
2. For each direct child of a facet, ask which question its statement or summary answers. When another facet answers
   it, `kx_move` the child there, with a rationale naming the question and the facet note that puts it there. A
   precondition of one method goes under that method in methods when one holds it; when none does, leave it and say
   so. A child mixing two facets moves by the question it mainly answers, unchanged. A child whose home is outside
   {{node}} (another change class, or the body, task or perception branches): `kx_report` `elsewhere` with the
   closest node as target; it stays. When it fits where it is, or you are not sure, keep it: a move needs a clear
   answer.
3. A facet taken over by one method: when at least three of its children concern one particular method (or one
   kind of tool or object only that method uses) and methods has no child for it, `kx_regroup` those children
   inside the facet under one category named for the method, then `kx_move` that category into methods, where it
   is that method with what sets it apart. When methods already has that method, move the children under it.
4. Preserve the facet roles. Regroup a crowded facet before moving additional children. Verify the resulting paths.

Reply at the end with one line per moved or reported child (old id, new id or target, reason), then for each facet
the number of children kept.

## Category {{node}} now
{{subtree}}

## Earlier findings
{{findings}}
