"""Strict JSON schemas (for `codex exec --output-schema`) of every model step's reply: ars.video-triage.v1,
ars.video-selection.v1, ars.video-analysis.v2, ars.video-clusters.v1, ars.video-judge.v1,
ars.video-attach.v1 and ars.video-clip-choice.v1. Every object lists all its
properties as required and allows no others; content rules beyond structure are checked in qc.py."""
import json
from pathlib import Path

FEIX = ('Large Diameter', 'Small Diameter', 'Medium Wrap', 'Adducted Thumb', 'Light Tool', 'Prismatic 4 Finger',
        'Prismatic 3 Finger', 'Prismatic 2 Finger', 'Palmar Pinch', 'Power Disk', 'Power Sphere', 'Precision Disk',
        'Precision Sphere', 'Tripod', 'Fixed Hook', 'Lateral', 'Index Finger Extension', 'Extension Type', 'Distal Type',
        'Writing Tripod', 'Tripod Variation', 'Parallel Extension', 'Adduction Grip', 'Tip Pinch', 'Lateral Tripod',
        'Sphere 4 Finger', 'Quadpod', 'Sphere 3 Finger', 'Stick', 'Palmar', 'Ring', 'Ventral', 'Inferior Pincer',
        'none fits', 'n/a')
STRUCTURAL = ('free rigid', 'articulated part', 'thin sheet', 'cord', 'soft solid', 'liquid', 'grains', 'paste',
              'region', 'fixture', 'living')
LEVELS = ('activity', 'task', 'step', 'sub_action', 'micro')
CONF = ('high', 'medium', 'low')
VERDICTS = ('agrees', 'contradicted_by_frames', 'not_visible', 'missing_in_annotation')
NOVELTY = ('new', 'refines', 'exists')

S = {'type': 'string'}
N = {'type': 'number'}
I = {'type': 'integer'}
T = {'type': 'array', 'items': N, 'description': '[start, end] in clip seconds'}


def E(*values):
    return {'type': 'string', 'enum': list(values)}


def O(**props):
    return {'type': 'object', 'additionalProperties': False, 'required': list(props), 'properties': props}


def A(item):
    return {'type': 'array', 'items': item}


def analysis():
    micro = O(hand=E('left', 'right', 'both'), type=S, t=T, object=S, object_part=S, hand_part=S,
              grasp=O(feix=E(*FEIX), opposition=E('palm', 'pad', 'side', 'none')), direction=S, detail=S,
              confidence=E(*CONF))
    sub = O(id=S, label=S, t=T, purpose=S, micro=A(micro))
    step = O(id=S, label=S, t=T, purpose=S, why_this_way=S, alternatives_not_taken=A(S), sub_actions=A(sub))
    task = O(id=S, label=S, t=T, purpose=S, steps=A(step))
    card = O(id=S, title=S, statement=S, example=S, depends_on=S, mechanism=S, applies_when=S,
             branch={'type': 'integer', 'enum': [1, 2, 3, 4, 5, 6]}, proposed_parent=S, level=E(*LEVELS),
             evidence=A(O(t=T, what=S)))
    return O(
        schema=E('ars.video-analysis.v2'), status=E('final', 'skipped'), skip_reason=S,
        clip=O(id=S, duration_s=N, view=E('egocentric', 'third-person'), setting=S,
               skill_level=E('novice', 'casual', 'practised', 'expert', 'unclear')),
        scene=O(objects=A(O(id=S, name=S, structural_class=E(*STRUCTURAL), parts=A(S), initial_state=S)),
                environment=A(S)),
        hierarchy=O(activity=S, tasks=A(task)),
        role_timeline=A(O(t=T, left=S, right=S, note=S)),
        contacts=A(O(a=S, b=S, t=T, kind=E('grasp', 'touch', 'support', 'press', 'friction-drag', 'tool-contact'))),
        env_contacts=A(O(object=S, env=S, t=T, kind=S)),
        state_changes=A(O(object=S, kind=E('pose', 'articulation', 'deformation', 'containment', 'attachment', 'amount',
                                            'surface', 'device'), **{'from': S}, to=S, t=T, confidence=E(*CONF))),
        gaze=A(O(t=T, target=S, evidence=S)),
        errors_corrections=A(O(t=T, what=S, cause_guess=S, recovery=S)),
        constraints=A(O(kind=E('clearance', 'obstacle', 'fragility', 'order', 'orientation', 'support', 'safety',
                               'other'), statement=S, t=T)),
        cannot_judge=A(O(what=S, why=S)),
        annotation_comparison=A(O(annotation=S, t=T, verdict=E(*VERDICTS), note=S)),
        frames_used=A(O(t=T, interval=N, width=I, why=S, changed=S)),
        cards=A(card),
        session_decision=O(next=E('continue', 'fresh'), reason=S))


def triage():
    cand = O(id=S, activity=S, objects=A(S), materials=A(O(what=S, cls=E(*STRUCTURAL))), hand_organisation=S,
             tool_use=S, setting=S, region=S, view=E('egocentric', 'third-person'),
             skill=E('novice', 'casual', 'practised', 'expert', 'unclear'), manipulation_density=E('low', 'medium', 'high'),
             image_quality=S, windows=A(O(t=T, why=S)), expected_new_knowledge=A(S), near_duplicate_of=S,
             decision=E('keep', 'drop'), priority=I, reason=S)
    return O(schema=E('ars.video-triage.v1'), group=S, candidates=A(cand))


def selection():
    sel = O(clip=S, cand=S, t=T, why=S)
    return O(schema=E('ars.video-selection.v1'), selected=A(sel), not_selected=A(O(cand=S, reason=S)),
             diversity_notes=S)


def clips():
    score = {'type': 'integer', 'enum': [0, 1, 2]}
    scores = O(**dict.fromkeys(('coherent', 'end_state_visible', 'judgeable', 'robot_feasible', 'manipulation',
                                'quick_for_person', 'substantive', 'complete'), score))
    choice = O(rank=I, start_s=N, end_s=N, task=S, incidental=S, why=S, scores=scores)
    return O(schema=E('ars.video-clip-choice.v1'), candidates=A(O(rank=I, scores=scores, why=S)), clips=A(choice))


def clusters():
    c = O(id=S, title=S, statement=S, example=S, depends_on=S, mechanism=S, applies_when=S,
          branch={'type': 'integer', 'enum': [1, 2, 3, 4, 5, 6]}, level=E(*LEVELS), proposed_parent=S, cards=A(S))
    return O(schema=E('ars.video-clusters.v1'), clusters=A(c), unclustered=A(O(card=S, reason=S)))


def judge():
    v = O(cluster=S, verdict=E(*NOVELTY, 'off_scope'), nodes=A(S), parent=S, reason=S)
    return O(schema=E('ars.video-judge.v1'), verdicts=A(v))


def attach():
    r = O(cluster=S, outcome=E('written', 'refined', 'review', 'nothing_new', 'elsewhere', 'no_fitting_parent', 'off_scope', 'rejected',
                               'budget'), nodes=A(S), note=S)
    return O(schema=E('ars.video-attach.v1'), results=A(r))


ALL = {'analysis': analysis, 'triage': triage, 'selection': selection, 'clusters': clusters, 'judge': judge,
       'attach': attach, 'clips': clips}


def write(folder):
    """Write every schema to <folder>/<name>.schema.json; returns {name: path}."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, f in ALL.items():
        p = folder / f'{name}.schema.json'
        p.write_text(json.dumps(f(), indent=1), encoding='utf-8')
        out[name] = p
    return out
