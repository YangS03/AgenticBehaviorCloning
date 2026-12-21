# SPDX-License-Identifier: Apache-2.0
"""Goal state and close semantics."""
from dataclasses import dataclass, field
import math
from itertools import chain
from ars.base.contracts.physics.seam import CONTACTS_AFTER_RESTORE
from ars.base.contracts.scene.rules import resolve
from ars.base.contracts.scene.stitches import stitch_value
from ars.base.contracts.world_frame import METRES_PER_UNIT, rotation_matrix
from ars.base.tasks.measures import MEASURES, measure
from ars.base.tasks.particle_goals import normalised, particle_value
from ars.base.tasks.python_goal import python_check


# Every bound comparison of Goal evaluation goes through within() / at_most() / held_for(): a value counts as inside a
# bound when it is within BOUND_ULPS machine epsilons (of the value's dtype) of it, relative to the bound's magnitude
# (no absolute floor: a bound in small units, e.g. a piece volume in m^3, keeps its own precision; a 0 bound is exact). The
# published physics state is float32 (Python floats in a sample are float32 values), so a plain float takes float32's
# epsilon; a numpy or torch value takes its own dtype's. Round-off of an unnormalised float32 rotation (a direction
# cosine of 1.000000127 against an upper bound of 1) is then inside, a real excess is not.
BOUND_ULPS = 4
FLOAT32_EPS = 2.**-23
_EPS_BY_BYTES = {2: 2.**-10, 4: FLOAT32_EPS, 8: 2.**-52}   # IEEE half / single / double (no numpy import here)


def _exact(value):
    """Integer counts and flags compare exactly."""
    dtype = getattr(value, 'dtype', None)
    return isinstance(value, (bool, int)) or dtype is not None and getattr(dtype, 'kind', 'f') in 'biu'


def value_eps(value):
    """Machine epsilon of `value`'s dtype: numpy / torch values carry it, a Python float is a published float32 value."""
    dtype = getattr(value, 'dtype', None)
    if dtype is None:return FLOAT32_EPS
    if hasattr(dtype, 'is_floating_point'):   # torch.dtype
        return _EPS_BY_BYTES.get(dtype.itemsize, FLOAT32_EPS) if dtype.is_floating_point else 0.
    return _EPS_BY_BYTES.get(dtype.itemsize, FLOAT32_EPS) if dtype.kind == 'f' else 0.


def bound_slack(bound, eps):
    """The tolerance at `bound`: BOUND_ULPS * eps * |bound|, relative to the bound's scale (tensor bounds stay tensors)."""
    return BOUND_ULPS * eps * abs(bound)


def at_most(value, upper, eps=None):
    """value <= upper within the float tolerance (eps: the value's dtype epsilon unless given)."""
    if _exact(value):return value <= upper
    return value <= upper + bound_slack(upper, value_eps(value) if eps is None else eps)


def within(value, lower, upper, eps=None):
    """lower <= value <= upper within the float tolerance: the one bound comparator of Goal evaluation (host
    GoalEvaluator and the batched GoalProgram of app.learning.tasks.goal.rewards)."""
    if lower is None:return at_most(value,upper,eps)
    if upper is None:return at_most(-value,-lower,eps)
    if _exact(value) and not hasattr(value, 'shape'):return lower <= value <= upper
    eps = value_eps(value) if eps is None else eps
    return (lower - bound_slack(lower, eps) <= value) & (value <= upper + bound_slack(upper, eps))


def held_for(held, seconds, eps=FLOAT32_EPS):
    """A hold_for timer `held` (seconds, float or tensor) has reached `seconds` within the float tolerance of the
    published time (float32 unless `eps` is given)."""
    return held >= seconds - bound_slack(seconds, eps)


def cosine(value):
    """A mathematically bounded cosine, clamped to [-1, 1] (round-off of a normalised rotation)."""
    return max(-1., min(1., float(value))) if math.isfinite(value) else math.nan


@dataclass
class Verdict:
    success: bool=False
    reward: float=0.
    metrics: dict=field(default_factory=dict)


class GoalEvaluator:
    def __init__(self,goal):
        self.goal=goal
        self.reset()

    def reset(self):
        self._latched={};self._since={}

    def __call__(self,snapshot):
        if (snapshot.get('contact_pairs') or {}).get('reason') == CONTACTS_AFTER_RESTORE and self.goal.uses_contacts():
            # Wait for a solved sample before updating timers or latches.
            return self._restored(self.goal,snapshot,"goal")
        return self._evaluate(self.goal,snapshot,"goal")

    def _restored(self,g,s,label):
        if not g.uses_contacts():return self._evaluate(g,s,label)
        children=[]
        for i,child in enumerate(g.of):
            if g.kind=="during" and i==0 and (not self._latched.get(label+".opened") or self._latched.get(label+".closed")):
                continue
            if g.kind=="sequence" and i:
                times=self._latched.get(label+".rest",{}).get("times")
                if not times or times[i-1] is None:break
            children.append(self._restored(child,s,f"{label}.{i}"))
        metrics=self._merge(children)
        if g.kind in {"all","any","at_least"}:
            known=[metrics[f"{label}.{i}"] for i in range(len(g.of)) if f"{label}.{i}" in metrics]
            hits=sum(known);required=g.required_hits()
            if hits>=required or hits+len(g.of)-len(known)<required:
                metrics[label]=hits>=required
            return Verdict(hits>=required,min(1.,hits/required),metrics)
        if g.kind=="once" and self._latched.get(label):
            metrics[label]=True
            return Verdict(True,1.,metrics)
        return Verdict(metrics=metrics)

    def _sequence(self,g,s,label):
        now=s["time_s"]
        state=self._latched.setdefault(f"{label}.rest",{})
        times=state.setdefault("times",[None]*len(g.of))
        armed=state.setdefault("armed",[False]*len(g.of)) if g.strict else None
        prior=times.copy()
        metrics={}
        # A phase begins on the preceding hit, but can only finish at a later sample.
        for i,child in enumerate(g.of):
            key=f"{label}.{i}"
            if i and times[i-1] is None:break
            if i:
                previous=prior[i-1]
                expired=previous is not None and g.max_gap_s is not None and not at_most(now-previous,g.max_gap_s)
                if expired:
                    if armed:armed[i]=False
                    if times[i-1]!=now:continue
                    for store in (self._latched,self._since):
                        for name in list(store):
                            if name==key or name.startswith(key+"."):del store[name]
            result=self._evaluate(child,s,key)
            metrics.update(result.metrics)
            if armed and i:
                # A step already done before its predecessor does not count until it is undone and done again.
                armed[i]=armed[i] or not all(_met_now(c,result.metrics,name) for c,name in _new_parts(g.of[:i],child,key))
                metrics[f"{key}.already_met"]=not armed[i]
                if not armed[i]:continue
            if not result.success or i and (previous is None or expired or previous>=now):continue
            times[i]=now
        reached=sum(t is not None for t in times)
        done=reached==len(times)
        return Verdict(done,reached/len(times),{**metrics,f"{label}.reached":reached,label:done})

    def _button_sequence(self, goal, sample, label):
        state = self._latched.get(label + ".rest")
        if state is None:
            joints = [joint for entity in sample["articulations"]["entities"] for joint in entity["joints"]]
            labels = [joint["label"] for joint in joints]
            monitored = [joints[resolve(labels, key)] for key in goal.buttons]
            if any(joint["type"] not in {"PRISMATIC", "REVOLUTE"} for joint in monitored):
                raise ValueError("button_sequence requires slide or hinge joints")
            state = self._latched[label + ".rest"] = dict(indices=[j["q_start"] for j in monitored],
                                                 down=[None] * len(monitored), strokes=[], ambiguous=False)
        sign = 1 if goal.pressed > goal.released else -1
        edges = []
        for i, (name, index) in enumerate(zip(goal.buttons, state["indices"])):
            value = sign * sample["joint_q"][index]
            if at_most(value, sign * goal.released):
                state["down"][i] = False
            elif at_most(sign * goal.pressed, value) and state["down"][i] is False:
                state["down"][i] = True
                edges.append(name)
        if edges:
            state["strokes"].append(edges[0] if len(edges) == 1 else edges)
            state["ambiguous"] |= len(edges) > 1
        complete = (not state["ambiguous"] and all(down is False for down in state["down"]) and
                    tuple(state["strokes"]) == goal.expected)
        return Verdict(complete, float(complete), {label: complete, label + ".strokes": list(state["strokes"]),
                                                   label + ".ambiguous": state["ambiguous"]})

    def _evaluate(self,g,s,label):
        if g.kind == "button_sequence":return self._button_sequence(g,s,label)
        if g.kind=="sequence":return self._sequence(g,s,label)
        if g.kind=="during":
            gates=[self._evaluate(c,s,f"{label}.{i}") for i,c in enumerate(g.of[1:],1)]
            opened=self._latched.get(f"{label}.opened",False)
            if not opened and gates[0].success:self._since[label]=s['time_s']
            closed=self._latched.get(f"{label}.closed",False) or bool(opened and len(gates)>1 and
                    gates[1].success and s['time_s']>self._since.get(label,-1.))
            opened=opened or gates[0].success
            active=opened and not closed
            inner=self._evaluate(g.of[0],s,f"{label}.0") if active else Verdict()
            broken=self._latched.get(label,False) or (active and not inner.success)
            self._latched.update({f"{label}.opened":opened,f"{label}.closed":closed,label:broken})
            return Verdict(not broken,0. if broken else inner.reward,{**self._merge(gates),**inner.metrics,
                           f"{label}.opened":opened,f"{label}.closed":closed,f"{label}.broken":broken,
                           f"{label}.holding_now":inner.success,label:not broken})
        children=[self._evaluate(c,s,f"{label}.{i}") for i,c in enumerate(g.of)]
        if g.kind in {"all","any","at_least"}:
            satisfied=sum(r.success for r in children)
            required=g.required_hits()
            result=Verdict(satisfied>=required,min(1.,satisfied/required),self._merge(children))
        elif g.kind=="once":
            inner=children[0];latched=self._latched.get(label,False) or inner.success;self._latched[label]=latched
            result=Verdict(latched,inner.reward,{**inner.metrics,f"{label}.latched":latched,f"{label}.holding_now":inner.success})
        elif g.kind=="always":
            # The latch records a break: once the child fails, always stays false until reset (checkpointed with once).
            inner=children[0];broken=self._latched.get(label,False) or not inner.success;self._latched[label]=broken
            result=Verdict(not broken,0. if broken else inner.reward,{**inner.metrics,f"{label}.broken":broken,f"{label}.holding_now":inner.success})
        elif g.kind=="python":
            success,extra=python_check(g,s)
            result=Verdict(success,float(success),{**{f"{label}.{k}":v for k,v in extra.items()},label:success})
        elif g.kind=="hold_for":
            inner=children[0];now=s['time_s'];since=self._since.get(label,-1.)
            if not inner.success:since=-1.
            elif since<0:since=now
            self._since[label]=since;held=0. if since<0 else max(0.,now-since)
            result=Verdict(inner.success and held_for(held,g.seconds),inner.reward,{**inner.metrics,f"{label}.held_s":held,f"{label}.hold_progress":min(1.,held/g.seconds) if g.seconds>0 else 1.})
        else:
            if g.kind in MEASURES:
                # Cut, contact, indentation and rod leaves (base.tasks.measures); indentation keeps its start in the latches.
                value=measure(g,s,self._latched.setdefault(f"{label}.rest",{}) if g.kind in {"indentation","contact_time"} else None)
                if value is None:return Verdict(False,0.,{f"{label}.present":False,label:False})
            elif g.kind in {"particle_set_axis","particle_set_distance"}:value=particle_value(g,s)
            elif g.kind=="surface_clean":
                row=s["surface_state"][g.subject]
                value=row["regions"][g.other] if g.other else row["remaining"]
            elif g.kind=="surface_polished":
                # fraction of the area with gloss >= k / 100 at k = ceil(100 gloss) (wiping snapshot `polish`)
                polish=s["surface_state"][g.subject]["polish"]
                value=(polish["regions"][g.other] if g.other else polish["gloss_at_least"])[math.ceil(round(g.level*100,9))]
            elif g.kind=="body_axis":value=s['body_q'][resolve(s['body_names'],g.subject)][g.index]
            elif g.kind in {"piece_count","piece_volume","piece_length"}:
                state = s['pieces'][g.subject.split('/')[0]]
                if g.kind=="piece_count":
                    value=len(state)
                elif g.kind=="piece_length" and "/" not in g.subject:
                    # Every piece of the cable: the length farthest from the interval centre decides.
                    if g.lower is None:value=max(state.values())
                    elif g.upper is None:value=min(state.values())
                    else:value=max(state.values(),key=lambda v:abs(v-(g.lower+g.upper)/2))
                elif g.subject not in state:
                    return Verdict(False,0.,{f"{label}.present":False})
                else:
                    value=state[g.subject]
            elif g.kind=="temperature":
                value=s["temperature_k"].get(g.subject)
                if value is None:return Verdict(False,0.,{f"{label}.present":False,label:False})
            elif g.kind=="object_state":value=s['object_states'][g.subject]
            elif g.kind=="stitch":
                value=stitch_value(s,g.subject)
                if value is None:return Verdict(False,0.,{f"{label}.present":False,label:False})
            elif g.kind=="liquid_volume":
                row=s['particle_regions'][g.subject]
                if g.other in ('@target','@emitted') and 'emitter' in row:
                    value=row['emitter'][g.other[1:]+'_ml']
                else:
                    value=row['volumes_ml'][g.other]
            elif g.kind=="surface_pattern":value=s['surface_fluids'][g.subject][g.other]
            elif g.kind=="surface_canvas":value=s['surface_canvas'][g.subject][g.other]
            elif g.kind=="display_text":
                # The text the key display shows (its press events); reward: the share of the expected text typed so far.
                shown=s['surface_canvas'][g.subject]['text']
                typed=next((i for i,(a,b) in enumerate(zip(shown,g.other)) if a!=b),min(len(shown),len(g.other)))
                success=shown==g.other
                share=1. if success else typed/max(len(g.other),len(shown))
                return Verdict(success,share,{f"{label}.value":share,f"{label}.text":shown,
                                              f"{label}.presses":s['surface_canvas'][g.subject]['presses'],label:success})
            elif g.kind=="particle_load":
                # Downward force (N) the particles applied to the body over the last control step (two-way scenes).
                body=s['body_names'][resolve(s['body_names'],g.subject)]
                value=-s['particle_loads'].get(body,[0.,0.,0.])[2]
            elif g.kind=="film_state":value=s['film_state'][g.subject][g.other]
            elif g.kind in {"object_joint","object_joint_velocity"}:
                joints=[j for e in s['articulations']['entities'] for j in e['joints']]
                joint=joints[resolve([j['label'] for j in joints],g.subject)]
                if joint['type'] not in {"REVOLUTE","PRISMATIC"}:raise ValueError(f"{g.kind} requires a hinge or slide")
                value=s['joint_qd'][joint['qd_start']] if g.kind=='object_joint_velocity' else s['joint_q'][joint['q_start']]
            elif g.kind in {"object_link_axis","relative_pose"}:
                position,rotation=_relative(s,g.subject,g.frame)
                if g.kind=="object_link_axis":
                    value=position[g.index] if g.axis is None else cosine(rotation[g.index][g.axis])
                else:
                    distance=math.sqrt(sum((a-b)**2 for a,b in zip(position,g.position))) * METRES_PER_UNIT
                    target=rotation_matrix(g.quaternion)
                    angle=math.acos(cosine((sum(rotation[i][j]*target[i][j] for i in range(3) for j in range(3))-1)/2))
                    success=bool(at_most(distance,g.position_tolerance) and at_most(angle,g.angle_tolerance))
                    return Verdict(success,float(success),{f"{label}.position_error":distance,f"{label}.angle_error":angle,label:success})
            else:
                effector=next(e for e in s['effectors'] if e['id']==g.subject)
                value=s['joint_q'][effector['coordinates'][g.index]]
            if value is None:return Verdict(False,0.,{f"{label}.present":False,label:False})
            success=bool(within(value,g.lower,g.upper))
            result=Verdict(success,float(success),{f"{label}.value":value})
        result.metrics[label]=bool(result.success)
        return result

    @staticmethod
    def _merge(results):
        return {key:value for result in results for key,value in result.metrics.items()}


def _conjuncts(goal,label):
    """The conditions a waypoint requires together, with their metric names (nested `all` and `hold_for` opened)."""
    if goal.kind not in {"all","hold_for"}:return [(goal,label)]
    return [part for i,child in enumerate(goal.of) for part in _conjuncts(child,f"{label}.{i}")]


def _new_parts(earlier,goal,label):
    """The conditions of a waypoint that no earlier one required (all of them when it repeats earlier ones). Only these
    show whether the step itself was undone: a flicker in a carried-over condition says nothing about it."""
    required=[c for g in earlier for c,_ in _conjuncts(g,"")]
    parts=_conjuncts(goal,label)
    return [part for part in parts if part[0] not in required] or parts


def _met_now(goal,metrics,label):
    """Whether the Goal's condition holds in this sample, whatever a hold_for timer inside it has reached."""
    if goal.kind=="hold_for":return _met_now(goal.of[0],metrics,f"{label}.0")
    if goal.of:return sum(_met_now(c,metrics,f"{label}.{i}") for i,c in enumerate(goal.of))>=goal.required_hits()
    return bool(metrics.get(label,False))


def finite(snapshot):
    contacts = snapshot.get('contact_pairs') or {}
    if any(not math.isfinite(row[-1]) for key in ('pairs','patches') for row in contacts.get(key,())):return False
    if any(not any(pose[3:7]) for pose in snapshot.get('body_q',())):return False
    fields = [snapshot.get(field,[]) for field in ('body_q','body_qd','joint_q','joint_qd','particle_q','particle_qd')]
    return all(all(map(math.isfinite,chain.from_iterable(rows) if len(rows) and isinstance(rows[0],list) else rows)) for rows in fields)


def finish(verdict,*,diverged,request,step,limit,terminate_on_success):
    if diverged:verdict=Verdict(False,0.,{'diverged':True})
    reward=float(verdict.reward)
    info={'success':bool(verdict.success),'reward':reward if math.isfinite(reward) else 0.,'metrics':dict(verdict.metrics)}
    kind='diverged' if diverged else 'policy_request' if request else 'success' if verdict.success and terminate_on_success else 'truncated' if step>=limit else ''
    if kind:info['close_kind']=kind
    if kind=='policy_request':info['termination_reason']=request
    # As in the serial reference, success at the budget can set both flags.
    return kind in {'diverged','policy_request','success'},step>=limit,info


def _relative(snapshot, subject, frame):
    pose=snapshot['body_q'][resolve(snapshot['body_names'],subject)]
    rotation=rotation_matrix(normalised(pose[3:]));position=pose[:3]
    if frame=="world":return position,rotation
    base=snapshot['body_q'][resolve(snapshot['body_names'],frame)];basis=rotation_matrix(normalised(base[3:]))
    return ([sum(basis[j][i]*(position[j]-base[j]) for j in range(3)) for i in range(3)],
            [[sum(basis[k][i]*rotation[k][j] for k in range(3)) for j in range(3)] for i in range(3)])


OBJECT_SUBJECTS = {"relative_pose", "body_axis", "body_speed", "object_joint", "object_joint_velocity", "object_link_axis"}


def goal_moments(goals, samples, articulations=None):
    """[{name, sample, objects}] for {name, goal} rows: the first sample at which the Goal holds, evaluated in sample
    order so once and hold_for keep their state (None when it never holds), and the scene instances its leaves move."""
    from ars.base.tasks.definition import Goal
    out = []
    for row in goals:
        goal = Goal.parse(row["goal"])
        evaluator, first = GoalEvaluator(goal), None
        for index, sample in enumerate(samples):
            if evaluator(sample if articulations is None else {**sample, "articulations": articulations}).success:
                first = index
                break
        leaves, objects = [goal], []
        while leaves:
            g = leaves.pop()
            leaves.extend(g.of)
            names = [n for group in g.groups() for n in group] if isinstance(g.subject,tuple) else [g.subject] if g.kind in OBJECT_SUBJECTS else []
            for name in names:
                instance=name.split("/",1)[0]
                if instance not in objects:objects.append(instance)
        out.append(dict(name=str(row["name"]), sample=first, objects=objects))
    return out
