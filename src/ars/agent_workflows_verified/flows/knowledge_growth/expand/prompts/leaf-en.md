Write for someone who reads this leaf for the first time and has not seen the video or text it came from.
- Title `{zh, en}`: a plain phrase saying what to do or what to look at, at most twelve Chinese characters, and a
  short plain English twin. No coined short forms such as “tell X from Y” or “anchor-press curved overlay”.
- Statement `{en}`: one English sentence, English only. First the situation in a short clause, then who does what
  (the hand, the tool, the person), then briefly why it works. One rule per leaf. Name only the conditions that
  decide when the rule applies; leave out what every action needs anyway (the part can be reached, held or seen).
- Everyday words: call a thing what people call it (soft sticky material, debris or sparks), not an invented
  category term (flexible adhesive layer, removed material). Use a short clause instead of a stack of nouns (the
  receiving side moves too, not receiver response).
- The statement speaks of kinds of things; the concrete case goes in a separate `example` `{en}`: one short
  everyday task a reader knows, in which it is plain why the rule is needed (labelling a centrifuge tube). Say what
  is done to what; do not narrate a clip (no colours, no left or right hand). Use the source's task when it has
  one. No “For example:”.
- A note, when a leaf needs one, is `{en}` as well. Leaf statements, examples and notes have no Chinese.
- Neither field has numbers or brand names. When rewriting, keep the steps, the deciding conditions and any hedge.

Bad → good (the good wording is the target):
- Tell engagement from ejecta — When the working contact is occluded and the removed material's origin is visible,
  judge from the ejecta that the tool has engaged and roughly where, because the material is produced near the
  working interface.
  → **看飞出的碎屑判断已经切上 / Tell the tool is cutting from flying debris** — When you cannot see where the tool
  meets the workpiece, watch where debris or sparks fly from: once they appear the tool is in contact, and the
  contact is close to where they fly from. Example: cutting a steel pipe with an angle grinder while a hand hides
  the cut, so you watch the sparks.
- Anchor-press curved overlay — When a flexible adhesive layer and a curved surface are accessible, first fix a
  local part in alignment, then press the remaining material down section by section so it conforms to the curve.
  → **先粘牢一端，再顺着曲面压平 / Fix one end, then smooth along the curve** — When putting soft sticky material
  on a curved surface, first press a short stretch down to fix its position, then press it on bit by bit along the
  curve, so it neither goes askew nor wrinkles. Example: labelling a centrifuge tube.
- Tell transfer from load and receiver — When the release is occluded but the load before and after and the
  receiver's response are visible, a lighter load with a matching change at the receiver suggests the material was
  transferred, though other causes remain possible.
  → **看两边的变化判断是否倒进去 / Watch both sides to tell if material transferred** — When you cannot see the
  material fall, the container in your hand getting lighter while the receiving side moves too means it has
  probably gone in, but check for other causes. Example: pouring beans into a paper bag whose rim blocks the view.
- **按住软面的边防止它跑 / Pin a soft sheet by its edge** — When working on one spot of a spread-out cloth or sheet
  of paper, hold down an edge outside the working area so the material does not slide along with your hand.
  Example: wiping a stain off a tablecloth while the other hand holds down one corner.

Branch 1 (world description) and 4.1.4 (contact through a tool) add these rules; in branch 1 they replace the
action wording above.
- First ask whether the node is one thing you can point to or a concept: a class with several common kinds, so a
  reader would ask "which one?" (metals, strainers and colanders, serial open chains). A concept is a category: a category summary of what the
  class covers and a split by a difference in the world; growth adds its kinds as children later, and a category
  with no children yet is fine. Never turn a concept into a leaf by picking one kind or inventing an example. A
  concept needs a good name too: an everyday or encyclopedia class name, never a coined or method-shaped one.
- A leaf names one thing a reader can point to in a video or scene. Branch 1: a kind of object or part, a property
  value, a relation, a mechanism type or a state. 4.1.4: one visible tool action (pick, hold, align, push, withdraw,
  put down, hand over).
- Title: the everyday name, or a standard term that has its own encyclopedia entry; at most one modifier before the
  head word. No stacked modifiers, no coined "X part / X zone" class names, no method names.
- Branch-1 statement `{en}`: one English sentence, what it is (what it looks like or is made of), then one cue you
  can see, hear or feel when you meet it. Never how a simulator checks, models or computes it ("the simulator can
  check ...", "ray cast ...").
- Not a branch-1 leaf: a modelling recipe, a measuring or judging method, a solver parameter, planning advice, or
  estimating a value from video. Report estimation `elsewhere` (6.4) and how to push, grasp or place `elsewhere`
  (branch 2 or 4.2); report a simulation method (how to model, measure, judge or read it in a simulator)
  `elsewhere` with target 1.5.1 object modelling, 1.5.2 property measurement, 1.5.3 relation judging or 1.5.4
  state reading (branch 1.5, Simulation representation and judging, where such methods are leaves).
- A branch-1 category is complete when the three commonest home, kitchen or workbench cases each have a child: at
  least three concrete leaves, two only for a truly two-valued split. Its split is a difference in the world (kind,
  form, material, relation, state value), never a modelling or measuring aspect. No catch-all leaf ("other ...").

Branch-1 bad → good:
- 内角板边承托夹 / Inner-corner panel-edge support clamp — "the clamp limits retreat from behind the edge; the
  simulator can check the clamp face covers the support area" → **搁板托 / Shelf support pin** — A small peg in a
  hole of a cabinet side that a shelf corner rests on; pull one out and that corner of the shelf drops. Example:
  moving the shelf pins up one row of holes to raise a bookcase shelf.
- 视线被挡 / Line of sight blocked — "cast a ray from the viewpoint to the target ..." → **被挡住看不见 / Hidden
  behind something** — Something opaque sits between the camera and the target, so only the front object shows;
  another viewpoint or moving it reveals the target. Example: from the table edge the cup body hides the handle.
- Axis-aligned vs oriented bounding box, too small a visible fraction → measuring methods, not things:
  `elsewhere` 1.5.2 / 1.5.3.
- Closed surrounding profile (a concept with a coined name) → the category **闭口扳手头 / Closed wrench heads**, its
  kinds grown later; not a leaf about one of them.
- Good as they are: Leaning (a relation), Spring detent (a mechanism), Seat the wrench fully before pulling
  (4.1.4); Foam and cork is a good concept (a material class) to grow, not a leaf to give an example.
