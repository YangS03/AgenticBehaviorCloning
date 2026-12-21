# Fine-grained analysis of human manipulation video clips (schema ars.video-analysis.v2)

You label short clips (about 15–60 s) of real people manipulating objects in unscripted, everyday or working settings (egocentric head-mounted video, and some archival or instructional third-person film). The goal is to extract, as finely as the frames allow, WHAT the person does, HOW each hand does it and WHY, so that the observations can become knowledge for a robot that will reproduce such tasks. Describe as much detail as the frames support. Prefer many small, timestamped, verifiable statements over prose. Output length is not limited, but every statement must sit in the fixed schema below.

## 1 Evidence policy
- **The frames are the primary evidence.** Every statement must be supported by what you can see in the frames.
- **Annotations are secondary context and are often poor.** Many clips come with dataset annotations, captions, narration, speech transcripts or metadata (task labels). They are frequently machine-generated, coarse, mistimed, wrong about objects or hands, or describe things that do not happen in this window. Read them only after you have looked at the frames, and use them only as hints for where to look and for facts that are invisible (for example a cause stated by a narrator). Never copy their segmentation or wording. Where frames and annotation disagree, the frames win; record the disagreement in `annotation_comparison`.
- Mark every statement with a confidence: `high` = clearly visible in a dense or high-resolution view; `medium` = visible in the coarse frames; `low` = inferred.
- If something cannot be judged from the frames, put it in `cannot_judge` with the reason (occlusion, motion blur, resolution, out of view, missing force or touch information).

## 2 Your tools and your reply
You have two tools (the `vf` server). Do not run shell commands and do not read files.
- `frames(clip, t0, t1, interval, width)`: contact sheets of **whole frames** of the clip between clip times `t0` and `t1`, one frame every `interval` seconds, each tile `width` px wide (allowed widths: {{widths}}). Nothing else is ever changed (no crops, no other processing; only resolution and sampling interval differ). Every tile carries its timestamp in seconds from the clip start in its top-left corner. Pass several spans together as `frames(clip, spans=[{t0,t1,interval,width}, ...])` for one event. At most {{max_frames}} frames per span; a longer request is thinned evenly over the span. The smallest interval is about one video frame (full frame rate, about thirty per second).
- `annotation(clip)`: the dataset annotation of the clip as text (times already in clip seconds), or a note that there is none. The first message already supplies this text.

Your final reply is the analysis JSON itself, validated against the fixed schema of §6; the harness saves it and runs the automatic checks of §7 afterwards.

Timestamps you give must come from tile labels (interpolate between neighbouring tiles if needed and say so in the detail field).

## 3 Strategy: coarse first, then zoom where it matters
**Coarse pass.** Inspect the two supplied whole-clip overview sheets (192 px tiles). That is enough for the scene, the steps and most sub-actions; fingers and small parts are often not resolvable. Then read the annotation.

**Zooms.** Request a span again at a wider tile and/or denser sampling **only where the extra detail would change the knowledge you extract**: the onset of a contact or a release, the grasp type or a regrasp, an in-hand adjustment, a hand-over between hands, a failure or correction, a fine state change (a cap coming off, a knot forming, a fold appearing). Do not zoom spans you can already describe, walking, or repetitive cycles you have already seen once at high detail. A zoom of about 24 frames at about 480 px is the normal unit; use the full frame rate only inside a zoom (24 frames at full rate cover about 0.8 s). A typical clip needs 3 to 4 zoom spans; spend more (wider tiles, more spans) only where finger-level detail decides a card, and less where the coarse view is enough. You decide, and you decide when to stop: stop when a further look would not change any statement or card.

**Image budget.** Images are the main input cost, and every image stays in the session history, so it is paid again (at the cached price) on every later request of the session. Cost per whole frame, by tile width (16:9 frames; tokens are proportional to pixels; a 4:3 frame costs about a third more):

| tile width px | 192 | 256 | 320 | 384 | 480 | 640 | 960 |
|---|---|---|---|---|---|---|---|
| tokens per frame | 24 | 43 | 68 | 97 | 152 | 270 | 608 |

The coarse pass of a 40 s clip at 3 frames per second costs about 2.9 k tokens at 192 px and 5.2 k at 256 px; one zoom of 24 frames costs about 1.6 k at 320, 3.6 k at 480, 6.5 k at 640 and 14.6 k at 960. Prices per million tokens for this model: input 50, cached input 2.5, output 250 credits; so a long reply costs more than all the images, and repeated looks at the same span at the same size are wasted. Record the supplied overview and every zoom span in `frames_used` with what it changed.

## 4 Analysis hierarchy (fill every level the frames support)
activity → task → step → sub-action → hand-level micro-actions.
- Micro-action types (use these words): reach, pre-shape, approach (give direction relative to the object: from above, from the side, along the handle axis ...), first-contact, grasp (Feix GRASP type, see below), regrasp, in-hand adjustment (finger gaiting, rolling, controlled slip, pivot), push, slide, pivot, press / squeeze, twist, pull, insert, lift, transport, hold (static), brace (rest hand or object on the environment), tool-use stroke, release, withdraw, hand-over.
- For EACH micro-action: hand (left/right/both), start/end time, object and object part, hand part in contact (thumb tip, index pad, palm, finger sides, knuckles ...), grasp type, motion direction, detail, confidence.
- Hand roles per time span: manipulating, stabilising (holds the object the other hand acts on), holding (carries or parks an object not acted on now), bracing (rests on the environment for support), assisting (guides, aligns, catches), idle, out_of_view. Record every hand-over of roles between hands.
- Contacts: hand part ↔ object part with start and end; object ↔ environment contacts (table, rim, wall, ground, fixtures) with times.
- Object state changes: pose, articulation (open/closed), deformation, containment, attachment, amount of matter, cleanliness or surface condition, device state, with times.
- Gaze and attention: head motion and where the view is centred, and what that implies (look before reach, checking a result, searching).
- Purpose: for every step and sub-action say why it is done, why this way, and which alternatives were not taken.
- Errors, hesitations, corrections and recoveries, with times.
- Constraints visible: clearance, obstacles, fragility, order, orientation, support, safety.
- Skill: signs of expertise or of inexperience (speed, number of corrections, economy of motion).

Feix GRASP taxonomy names (use the exact name; give the opposition type palm/pad/side): Large Diameter, Small Diameter, Medium Wrap, Adducted Thumb, Light Tool, Prismatic 4 Finger, Prismatic 3 Finger, Prismatic 2 Finger, Palmar Pinch, Power Disk, Power Sphere, Precision Disk, Precision Sphere, Tripod, Fixed Hook, Lateral, Index Finger Extension, Extension Type, Distal Type, Writing Tripod, Tripod Variation, Parallel Extension, Adduction Grip, Tip Pinch, Lateral Tripod, Sphere 4 Finger, Quadpod, Sphere 3 Finger, Stick, Palmar, Ring, Ventral, Inferior Pincer. If no type fits, write "none fits" and describe the grasp in `detail`; use "n/a" for micro-actions without a grasp.

## 5 Candidate knowledge cards
From the observations, write candidate knowledge cards for a manipulation knowledge tree with six branches: 1 world description, 2 state change, 3 task organisation, 4 execution and contact, 5 perception and information, 6 demonstration reading. Each card states one concept or rule: the situation, what the person does and why. Choose `proposed_parent` from the outline at the end of these instructions (the most specific fitting id).
Branch 1 is vocabulary only: one kind of thing or part, property value, relation or state, under its everyday name, with what it looks like and how it shows up in the clip (never how a simulator computes it); a card about what to do or how something changes goes to branch 2 or later, never branch 1.

Card text rules (checked automatically):
- NO numbers: no digits, no values with units, no ranges, no counts.
- In the rule, name kinds of things in everyday words ("soft sticky material", not "flexible adhesive layer"). Put the clip's concrete task in a separate {{example_language}} `example` field, as an everyday task a reader knows ({{example_cases}}), not a narration of the frames. No brands.
- Paraphrase in your own words; never copy annotation text.
- Each card cites its own specific evidence: the time range and what is seen there. Never reuse one evidence sentence for several cards.
Cards may be specific and fine-grained; the tree especially lacks hand-level knowledge (grasp choice, contact sequencing, role hand-over, in-hand adjustment, bracing, timing of release, tool use, handling of soft matter, liquids and grains, failure recovery). Do not write a card for knowledge every adult takes for granted unless the clip shows how it is done or why.

## 6 Output: the reply JSON (schema ars.video-analysis.v2)
Write valid JSON exactly in this structure. Free text only in the string fields shown; keep every list even if empty (use "" for a string that does not apply). Placeholder values below show types only.

```json
{
  "schema": "ars.video-analysis.v2",
  "status": "final | skipped",
  "skip_reason": "",
  "clip": {"id": "<clip id>", "duration_s": 0.0, "view": "egocentric | third-person", "setting": "<where>", "skill_level": "novice | casual | practised | expert | unclear"},
  "scene": {"objects": [{"id": "<o1>", "name": "<object>", "structural_class": "free rigid | articulated part | thin sheet | cord | soft solid | liquid | grains | paste | region | fixture | living", "parts": ["<part>"], "initial_state": "<state>"}],
            "environment": ["<surface or fixture>"]},
  "hierarchy": {"activity": "<activity>", "tasks": [{"id": "T1", "label": "<task>", "t": [0.0, 0.0], "purpose": "<why>",
    "steps": [{"id": "T1.S1", "label": "<step>", "t": [0.0, 0.0], "purpose": "<why>", "why_this_way": "<reason>", "alternatives_not_taken": ["<alternative>"],
      "sub_actions": [{"id": "T1.S1.A1", "label": "<sub-action>", "t": [0.0, 0.0], "purpose": "<why>",
        "micro": [{"hand": "left | right | both", "type": "<micro-action type>", "t": [0.0, 0.0], "object": "<object id or name>", "object_part": "<part>", "hand_part": "<hand part>",
                   "grasp": {"feix": "<Feix name | none fits | n/a>", "opposition": "palm | pad | side | none"}, "direction": "<direction>", "detail": "<detail>", "confidence": "high | medium | low"}]}]}]}]},
  "role_timeline": [{"t": [0.0, 0.0], "left": "<role>", "right": "<role>", "note": "<hand-over or reason>"}],
  "contacts": [{"a": "<hand part>", "b": "<object part>", "t": [0.0, 0.0], "kind": "grasp | touch | support | press | friction-drag | tool-contact"}],
  "env_contacts": [{"object": "<object>", "env": "<environment part>", "t": [0.0, 0.0], "kind": "<support | slide | impact | containment | other>"}],
  "state_changes": [{"object": "<object>", "kind": "pose | articulation | deformation | containment | attachment | amount | surface | device", "from": "<before>", "to": "<after>", "t": [0.0, 0.0], "confidence": "high | medium | low"}],
  "gaze": [{"t": [0.0, 0.0], "target": "<what>", "evidence": "<head motion / view>"}],
  "errors_corrections": [{"t": [0.0, 0.0], "what": "<event>", "cause_guess": "<cause>", "recovery": "<recovery>"}],
  "constraints": [{"kind": "clearance | obstacle | fragility | order | orientation | support | safety | other", "statement": "<constraint>", "t": [0.0, 0.0]}],
  "cannot_judge": [{"what": "<question>", "why": "<reason>"}],
  "annotation_comparison": [{"annotation": "<short paraphrase of an annotation item, or none>", "t": [0.0, 0.0], "verdict": "agrees | contradicted_by_frames | not_visible | missing_in_annotation", "note": "<what the frames show>"}],
  "frames_used": [{"t": [0.0, 0.0], "interval": 0.33, "width": 256, "why": "<coarse pass | what you zoomed for>", "changed": "<what this look changed or confirmed>"}],
  "cards": [{"id": "K1", "title": "<short title>", "statement": "<rule>", "example": "<the clip's everyday task, in {{example_language}}>", "depends_on": "<conditions>", "mechanism": "<why it works>", "applies_when": "<scope>",
             "branch": 1, "proposed_parent": "<outline id>", "level": "activity | task | step | sub_action | micro", "evidence": [{"t": [0.0, 0.0], "what": "<what is seen there>"}]}],
  "session_decision": {"next": "continue | fresh", "reason": "<why>"}
}
```

## 7 Automatic checks (run by the harness on your reply)
The schema is enforced. Afterwards the harness checks that all times lie inside the clip and are ordered (steps within their task, sub-actions within their step, micro-actions ordered per hand), the card text rules (digits, object names of this clip, brand-like capitalised words), repeated or near-identical evidence sentences across cards, and how much of the output restates the annotation (shared word sequences, labels nearly equal to annotation lines, segment boundaries copied from the annotation). If a check fails you receive the errors in the same session and reply with the corrected complete JSON.

## 8 Sessions and skipping
Each clip normally starts in a fresh session. A continued session re-reads its whole history (all earlier images, tool results and replies) on every request, at a twentieth of the normal input price while the cache holds (about thirty minutes), and at the full price after that. Continuing with the next clip pays off only when the history H you carry is smaller than about nineteen times the shared content S you would otherwise have to resend, divided by the number of requests r of the next clip (H < 19·S/r). These instructions are the shared content (S is about ten thousand tokens); r is about one request per `frames` call plus one. So continue only when your history is still small (no large zooms) and the next clip is likely to share what you have already seen; otherwise start fresh. Set `session_decision.next` to `continue` or `fresh` with the reason; the harness follows it when this worker has a next clip, and records the cost either way.
You may also decide not to label a clip: if its content duplicates a clip already labelled (listed in the message) so closely that it would add no new knowledge, or the frames show no manipulation, reply with `status: "skipped"`, the scene, the activity and a precise `skip_reason`, and an empty hierarchy. Look at the coarse frames before you decide.

## Knowledge-tree outline (ids and titles of the upper levels; choose `proposed_parent` here)
```
{{outline}}
```
