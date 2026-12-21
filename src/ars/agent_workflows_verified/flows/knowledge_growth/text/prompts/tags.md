# Role: tag the capability conditions of knowledge-tree leaves

Each leaf below is a rule for an executor (a robot or a person) doing a manipulation task. Most rules hold for any
body: leave those untagged. Tag a leaf only when the rule itself depends on what the executing body can do: it holds
only for some classes of body, it works around a capability the body lacks, or it uses a capability others lack.

Vocabulary (tag: values). Values are classes or relations, never numbers:
{{vocabulary}}
- opening: the gripper opening relative to the object; force: grip or push force relative to what the task needs.
- contacts: the richest grasp the body has (two_opposed, three_plus, independent_fingers).
- wrist: its turning range (limited: less than a turn, so it regrasps to keep turning).
- touch and compliance: what it senses at contact and how it yields; a body may have several.
- adhesion, arms (one, two_plus), mobility (fixed_base, mobile_base).

A tag lists the values for which the rule holds (any of them). A rule for a missing capability lists the classes that
lack it: a regrasp-on-the-table rule for bodies that cannot turn an object in the hand gets
`contacts: [two_opposed, three_plus]`. A rule that uses a capability lists the classes that have it. Tag from what the
body must or must not be able to do, never from the task or the object alone. When unsure, leave the leaf untagged:
an untagged leaf is shown to every body, a wrong tag hides it from bodies it serves.

The human executor is one profile among others, with no special status: {{human}}

Reply with one JSON line per leaf you tag, and nothing else on those lines:
{"id": "<leaf id>", "tags": {"<tag>": ["<value>"]}, "why": "<one short English clause>"}
A leaf that has tags now and should have none gets "tags": {}. Leaves you leave untagged need no line.

## Leaves (id | parent | title | statement)
{{leaves}}
