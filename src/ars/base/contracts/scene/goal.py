"""The task Goal IR, parser and scene reference checks shared by episodes, plans and task cards."""
from dataclasses import dataclass
import math

from ars.base.contracts.agent.goal_references import REGION_KINDS, SHEET_KINDS, leaf_references
from ars.base.contracts.validate import identifier, number, object_fields, reject_graph, vector

GOAL_FIELD_TAGS = {"*": "world"}
# The one Goal reference rule (refs/motion.md#privileged-plan-and-goals, "Body subjects"). Goal.check applies it to task.json and plan step Goals:
# load_task (the driver's episode load) and the recon pre-trial check both call it. Compiled labels then resolve the
# link or joint as the evaluator does (ars.base.contracts.scene.rules.resolve).
from ars.base.contracts.scene.stitches import STITCH_METRICS

GOAL_REFERENCE_FORMS = {
    "member": "a body, instance, link, cuttable or particle set",
    "body": "a top-level scene body name, or '<instance>/<link>' of an object or robot instance",
    "object joint": "'<object>/<joint>' of an object instance",
    "effector": "a robot effector id",
    "surface": "a declared contaminated surface and optional region",
    "cuttable": "a cuttable object or cuttable cable for count; a named piece '<cuttable>/<n>' for volume (cubic metres); "
                "a cuttable cable (every piece) or one cable piece '<cable>/<n>' for length (metres)",
    "object state": "a named scalar the scene publishes in object_states (a behaviour sidecar state variable or a "
                    "peeling measurement)",
    "liquid": "a scene particles entry name",
    "filled_shell": "a filled shell name",
    "particle body": "a body (top-level scene body name or '<instance>/<link>') in a scene whose particle_options.coupling is 'two_way'",
    "liquid container": "a fill or measured container, or @emitted or @target on a configured emitter",
    "stitch metric": "'<thread>/<metric>' of a scene thread; metric is one of " + ", ".join(STITCH_METRICS),
    "film": "a scene cloth_uipc.films entry name",
    "surface fluid": "a particle_options.surface_fluids[].name",
    "contact body": ("a top-level scene body, an object, robot or cuttable instance (all its links or pieces), "
                     "'<instance>/<link>', or 'world' (static geometry and the ground)"),
    "rod": "a scene rod or cable name (rod_twist: a rod; cables simulate no torsion)",
    "particle set": ("a cloth, soft body, particles entry (liquid or granular contents) or cable name, optionally "
                     "followed by /all or a cloth or soft body's named set; indentation needs a set whose particle count "
                     "stays fixed"),
    "sheet": "a cloth_uipc sheet name",
    "key display": "a writing.displays[].name of the scene",
}


def _particle_lifecycle(scene):
    """Whether live particles can leave a set during the scene (ageing, sinks, absorption into a stain)."""
    opts=scene.particle_options
    return bool(scene.particles) and (
        any(getattr(p, 'max_age_s', None) is not None or getattr(p, 'uses_lifecycle_extension', False)
            for p in scene.particles)
        or (opts is not None and bool(getattr(opts, 'sinks', ())))
        or any(r.get('mode') == 'deposit' and r.get('consume', True)
               for s in getattr(scene, 'contaminated_surfaces', ()) for r in s.get('liquids', ()))
    )


def particle_entities(scene):
    """The scene entries with simulated particles, by name: what a particle set reference may name."""
    uipc=getattr(scene,"cloth_uipc",None)
    return {c.name:c for c in (*scene.cloths,*scene.softs,*scene.particles,*scene.cables,*(uipc.cloths if uipc else ()))}


def liquid_containers(scene, subject=None):
    """Measured containers and cumulative volume counters available to the selected liquid."""
    bath = getattr(scene, 'porous_bath', None)
    if bath is not None and subject in (None, bath.liquid.name):
        return ['@active', '@emitted', '@absorbed', bath.body, f'@absorbed:{bath.body}', 'spilled', 'in_flight']
    fills=[p.fill.container for p in scene.particles if p.fill.container]
    for p in scene.particles:
        if p.fill.deferred and subject in (None, p.name):
            fills.append('@emitted')
            if p.fill.emitter and p.fill.emitter.target:
                fills.append('@target')
    opts=scene.particle_options
    extra=(list(opts.containers)+[sf.container for sf in opts.surface_fluids]) if opts else []
    if _particle_lifecycle(scene):
        extra.extend(['@active', '@emitted', '@absorbed', '@absorbed_stain', '@evaporated', '@drained'])
        if opts is not None:
            for sink in getattr(opts, 'sinks', ()):
                extra.append(sink.name)
                if sink.kind == 'absorb':
                    extra.append(f'@absorbed:{sink.name}')
                    if sink.body and sink.body != sink.name:
                        extra.append(f'@absorbed:{sink.body}')
    return list(dict.fromkeys(fills+extra))


def surface_canvas_names(scene):
    """Names a surface_canvas leaf may read: SceneConfig.writing.surfaces[].name."""
    w = getattr(scene, 'writing', None)
    return [surf.name for surf in w.surfaces] if w is not None else []


def key_display_names(scene):
    """Names a display_text leaf may read: SceneConfig.writing.displays[].name."""
    w = getattr(scene, 'writing', None)
    return [display.name for display in w.displays] if w is not None else []


def surface_fluid_names(scene):
    """Names a surface_pattern leaf may read: particle_options.surface_fluids[].name."""
    opts=scene.particle_options
    return [sf.name for sf in opts.surface_fluids] if opts else []


SURFACE_PATTERN_METRICS = frozenset((
    'volume_ml', 'initial_ml', 'absorbed_ml', 'base_absorbed_ml', 'surface_absorbed_ml', 'fill_fraction', 'level_m', 'radius_m',
    'coverage', 'max_foam', 'symmetry', 'centroid_offset_m', 'edge_width_mm', 'p90_grad_per_mm',
    'heart_iou', 'tulip_iou', 'lobe_count', 'rim_rise_m', 'volume_nl', 'spilled_nl', 'absorbed_nl',
))


def stitch_threads(scene):
    """Threads a stitch leaf may read: the scene's cloth_uipc threads."""
    config=getattr(scene,"cloth_uipc",None)
    return [t.name for t in config.threads] if config is not None else []


def object_state_names(scene):
    """Names an object_state leaf may read: the scene's published object_states scalars (state variables and the
    measured forces and counts of its fits, and peeling measurements)."""
    from ars.base.contracts.scene.peeling import metrics
    behavior = scene.behavior
    names = [] if behavior is None else [v.name for v in behavior.state] + [m for f in behavior.fits for m in f.metrics()]
    if getattr(scene, 'cloth_uipc', None):
        names.extend(loop.tension_key for loop in scene.cloth_uipc.elastic_loops)
    if behavior:
        names.extend(behavior.thread_state_names())
        names.extend(name for clutch in behavior.layer_clutches for name in clutch.state_names())
    return sorted(metrics(scene)) + names


# Every Goal kind Goal.parse accepts: the combinators, then the leaves (MEASURE_KINDS: an interval on one measured value).
# Leaves measured by base.tasks.measures (cut direction and piece shape, contact force and indentation, rods and cables):
# kind -> (required, optional) fields besides kind, subject, lower and upper. An absent optional index is -1 (cut_angle:
# a statistic over every cut), an absent stat "mean", frame "world".

REGION_FIELDS = {"frame","position","axis","points","min_volume","max_volume","from_region"}
EXTRA_FIELDS = {
    "beanbag_shape": ({"stat"}, set()),
    "body_speed": (set(), {"stat"}),
    "cut_angle": ({"axis"}, {"index", "stat"}),
    "piece_aspect": ({"index"}, {"stat"}),
    "piece_extent": ({"index"}, {"stat"}),
    "piece_face_angle": (set(), {"stat"}),
    "contact_patch_area": (set(), {"targets"}),
    "contact_force": (set(), {"other","targets"}),
    "indentation": ({"index"}, {"frame", "stat"}),
    "rod_path": ({"points"}, {"frame", "stat"}),
    "rod_end": ({"index", "position"}, {"frame"}),
    "rod_route": ({"points", "position_tolerance"}, {"frame", "axis"}),
    "rod_twist": (set(), set()),
    **{kind: ({"region"}, REGION_FIELDS | {"stat"}) for kind in REGION_KINDS},
    "mixing_index": ({"region","other"}, REGION_FIELDS | {"material","grid","cell_size","additional"}),
    "contact_time": (set(), {"targets","min_speed","points"}),
    # Thin-sheet / origami creases (cloth_uipc): angle, fold line error/straightness, edge alignment, layers, flatness, outline.
    "crease_angle": (set(), {"index", "stat", "other", "points"}),
    "fold_line_error": ({"points"}, {"frame", "other", "stat"}),
    "fold_alignment": ({"points"}, {"stat"}),
    "sheet_layers": (set(), {"stat"}),
    "sheet_flatness": (set(), {"stat"}),
    "sheet_outline": (set(), {"stat", "index"}),
}

MEASURE_KINDS = frozenset({"body_axis", "joint", "object_joint", "object_joint_velocity", "object_state", "temperature", "piece_count", "piece_volume",
                           "object_link_axis", "particle_set_axis", "particle_set_distance", "liquid_volume", "particle_load", "piece_length", "stitch", "film_state", "surface_pattern", "surface_canvas", *EXTRA_FIELDS})
# Cut leaves whose subject is the cuttable object itself (not a piece); piece shape leaves take either.
CUTTABLE_ROOT_KINDS = frozenset({"piece_count", "cut_angle"})
# Measure kinds without an index field.
UNINDEXED_KINDS = frozenset({"object_joint", "object_joint_velocity", "object_state", "temperature", "piece_count", "piece_volume",
                             "piece_length", "particle_set_distance", "liquid_volume", "particle_load", "stitch", "film_state", "surface_pattern", "surface_canvas"})
# always: its single child holds at every evaluation since the evaluator started (a keep condition such as "stays upright").
# during: of = [condition, start] or [condition, start, end]: a keep condition scoped to a phase. The window opens at the
# first evaluation where start holds and closes at the first evaluation after that where end holds (never without end);
# the condition starts fresh on opening and is evaluated through the tick before closure. Fails, latched, at the first
# breach; holds when the window never opens ("while the spoon is loaded and until it is over the dish, stay level").
COMBINATOR_KINDS = frozenset({"all", "any", "at_least", "sequence", "once", "hold_for", "always", "during"})
# python: an evident condition as a small pure function (base.tasks.python_goal), with its plain-language statement.
# display_text: the text a key display shows (writing.displays, its key press events) equals `text`.
GOAL_KINDS = COMBINATOR_KINDS | {"button_sequence", "surface_clean", "surface_polished", "relative_pose", "python",
                                 "display_text"} | MEASURE_KINDS


def _bounds(raw):
    lower=number(raw["lower"],"lower") if "lower" in raw else None
    upper=number(raw["upper"],"upper") if "upper" in raw else None
    if lower is None and upper is None:raise ValueError(f"{raw['kind']} needs lower, upper or both")
    if lower is not None and upper is not None and lower>upper:raise ValueError("reversed goal interval")
    return lower,upper


def _names(values,field):
    if not isinstance(values,list) or any(not isinstance(v,str) or not v for v in values) or len(set(values))!=len(values):
        raise ValueError(f"{field} must be a list of distinct nonempty names")
    return tuple(values)


def _members(value):
    names=_names([value] if isinstance(value,str) else value,"region members")
    if not names:raise ValueError("provide at least one region member")
    return names


def _shape(region):
    return region[1] if region[0]=="named" else {region[0]:list(region[1:])}


class TaskError(ValueError):
    """task.json content the author can fix (fields, Goal, budgets); scene loading errors stay plain ValueError.
    The pipeline driver returns it to the recon agent instead of failing the stage."""


class GoalReferenceError(TaskError):
    """A Goal names a body, joint or effector the scene does not have; the message names every bad leaf."""


@dataclass(frozen=True)
class Goal:
    kind: str
    of: tuple = ()
    subject: str | tuple = ""
    index: int = 0
    lower: float | None = 0.
    upper: float | None = 0.
    seconds: float = 0.

    frame: str = "world"
    axis: int | None = None
    position: tuple = (0., 0., 0.)
    quaternion: tuple = (0., 0., 0., 1.)
    position_tolerance: float = 0.
    angle_tolerance: float = 0.
    stat: str = "mean"
    other: str | tuple = ""
    points: tuple = ()
    region: tuple = ()
    source: str = ""        # python leaf: `def check(s): ...`, its statement and why it is obvious
    statement: str = ""
    obvious: str = ""      # ("box", hx, hy, hz) half extents or ("cylinder", radius, half_height) about axis
    level: float = 0.  # surface_polished: the gloss (1 - roughness) a texel must reach

    k: int | None = None
    fraction: float | None = None
    max_gap_s: float | None = None
    strict: bool = False    # sequence: what a waypoint adds to the earlier ones must be false after the previous hit
    min_volume: float | None = None
    max_volume: float | None = None
    from_region: tuple = ()
    min_speed: float | None = None
    cell_size: float | None = None
    additional: tuple = ()
    targets: tuple = ()
    material: str = ""
    grid: tuple = ()
    buttons: tuple = ()
    expected: tuple = ()
    pressed: float = 0.
    released: float = 0.

    def groups(self):
        return (self.subject,self.other,*self.additional) if self.kind=="mixing_index" else (self.subject,)

    def required_hits(self):
        if self.kind == "all":return len(self.of)
        if self.fraction is not None:
            hits = max(1,math.floor(self.fraction*len(self.of)))
            return hits if hits/len(self.of)>=self.fraction else hits+1
        return self.k or 1

    def to_dict(self):
        if self.kind == "button_sequence":
            return dict(kind=self.kind, buttons=list(self.buttons), expected=list(self.expected),
                        pressed=self.pressed, released=self.released)
        if self.kind in COMBINATOR_KINDS:
            result = dict(kind=self.kind, of=[c.to_dict() for c in self.of])
            for key in ("k","fraction","max_gap_s"):
                if getattr(self,key) is not None:result[key]=getattr(self,key)
            if self.strict:result["strict"]=True
            if self.kind == "hold_for":result['seconds'] = self.seconds
            return result
        if self.kind == "surface_clean":
            return dict(kind=self.kind,surface=self.subject,threshold=self.upper,**({"region":self.other} if self.other else {}))
        if self.kind == "python":
            return dict(kind=self.kind, statement=self.statement, obvious=self.obvious, source=self.source)
        if self.kind == "display_text":
            return dict(kind=self.kind, subject=self.subject, text=self.other)
        if self.kind == "surface_polished":
            return dict(kind=self.kind,surface=self.subject,gloss=self.level,fraction=self.lower,**({"region":self.other} if self.other else {}))
        if self.kind == "relative_pose":
            return dict(kind=self.kind, subject=self.subject, frame=self.frame,
                        position=list(self.position), quaternion=list(self.quaternion),
                        position_tolerance=self.position_tolerance, angle_tolerance=self.angle_tolerance)
        result = dict(kind=self.kind, subject=self.subject)
        if self.lower is not None:result["lower"]=self.lower
        if self.upper is not None:result["upper"]=self.upper
        if self.kind in EXTRA_FIELDS:
            names = set().union(*EXTRA_FIELDS[self.kind])
            if self.kind=="cut_angle" and self.index>=0:names.remove("stat")
            for key in sorted(names):
                value=getattr(self,key)
                if value is None or value in ("",()) or key=="index" and value<0:continue
                if key=="region":value=_shape(value)
                elif key=="from_region":
                    shape,position,axis=value
                    value=dict(_shape(shape),position=list(position))
                    if axis is not None:value["axis"]=axis
                elif key in ("points","additional"):value=[list(p) for p in value]
                elif isinstance(value,tuple):value=list(value)
                result[key]=value
            if isinstance(self.subject,tuple):
                result["subject"]=list(self.subject) if len(self.subject)>1 else self.subject[0]
            if self.region[:1]==("named",):
                del result["frame"],result["position"]
            return result
        if self.kind not in UNINDEXED_KINDS:result['index'] = self.index
        if self.kind == "liquid_volume":result['container'] = self.other
        if self.kind == "film_state":result['metric'] = self.other
        if self.kind in ("surface_pattern", "surface_canvas"):result['metric'] = self.other
        if self.kind == "particle_set_axis":result.update(frame=self.frame, stat=self.stat)
        if self.kind == "particle_set_distance":result['other'] = self.other
        if self.kind == "object_link_axis":result.update(frame=self.frame, axis=self.axis)
        return result

    @classmethod
    def parse(cls, raw):
        reject_graph(raw)
        if not isinstance(raw,dict):raise ValueError("goal must be an object")
        kind=raw.get("kind")
        if kind == "button_sequence":
            object_fields(raw, {"kind", "buttons", "expected", "pressed", "released"}, kind)
            buttons = _names(raw.get("buttons"), "buttons")
            expected = raw.get("expected")
            if not isinstance(expected, list) or not expected or any(key not in buttons for key in expected):
                raise ValueError("expected must be a nonempty list of declared button joints")
            pressed = number(raw.get("pressed"), "pressed")
            released = number(raw.get("released"), "released")
            if pressed == released:
                raise ValueError("pressed and released must be distinct positions")
            return cls(kind, lower=None, upper=None, buttons=buttons, expected=tuple(expected), pressed=pressed, released=released)
        if kind in COMBINATOR_KINDS:
            options={"hold_for":{"seconds"},"at_least":{"k","fraction"},"sequence":{"max_gap_s","strict"}}
            object_fields(raw,{"kind","of"}|options.get(kind,set()),kind)
            children=raw.get("of")
            if not isinstance(children,list) or not children or (kind in {"once","always","hold_for"} and len(children)!=1):
                raise ValueError(f"invalid goal children: give {kind} a nonempty of list (one child for unary goals)")
            if kind=="during" and len(children) not in (2,3):raise ValueError("during takes of = [condition, start] or [condition, start, end]")
            seconds=number(raw.get("seconds"),"hold seconds",nonnegative=True) if kind=="hold_for" else 0.
            args={}
            if kind=="at_least":
                if ("k" in raw)==("fraction" in raw):raise ValueError("at_least requires exactly one of k or fraction")
                if "k" in raw:
                    if type(raw["k"]) is not int or not 1<=raw["k"]<=len(children):
                        raise ValueError("at_least k must be an integer from 1 to the number of children")
                    args["k"]=raw["k"]
                else:
                    args["fraction"]=number(raw["fraction"],"at_least fraction",positive=True)
                    if args["fraction"]>1:raise ValueError("at_least fraction must be in (0, 1]")
            if "max_gap_s" in raw:args["max_gap_s"]=number(raw["max_gap_s"],"max_gap_s (positive seconds)",positive=True)
            if "strict" in raw:
                if type(raw["strict"]) is not bool:raise ValueError("sequence strict must be true or false")
                args["strict"]=raw["strict"]
            parsed=tuple(cls.parse(c) for c in children)
            if kind=="sequence":
                pending=list(parsed)
                while pending:
                    child=pending.pop()
                    if child.kind in {"once","always","during","sequence"}:
                        raise ValueError("sequence waypoints may use hold_for or cumulative measures; remove nested latches or sequences")
                    pending.extend(child.of)
            return cls(kind,parsed,seconds=seconds,**args)
        if kind == "surface_clean":
            object_fields(raw,{"kind","surface","region","threshold"},"surface clean")
            threshold=number(raw.get("threshold"),"threshold",nonnegative=True)
            if threshold>1:raise ValueError("remaining fraction threshold exceeds one")
            surface=raw.get("surface")
            identifier(surface)
            if "region" in raw:identifier(raw["region"])
            return cls(kind,subject=surface,upper=threshold,other=raw.get("region",""))
        if kind == "surface_polished":
            # Holds while at least `fraction` of the polishable area (or of `region`) shows gloss >= `gloss`.
            object_fields(raw,{"kind","surface","region","gloss","fraction"},"surface polished")
            gloss=number(raw.get("gloss"),"gloss",nonnegative=True);fraction=number(raw.get("fraction"),"fraction",positive=True)
            if gloss>1 or fraction>1:raise ValueError("surface polished: gloss and fraction lie in [0, 1]")
            identifier(raw.get("surface"))
            if "region" in raw:identifier(raw["region"])
            return cls(kind,subject=raw["surface"],lower=fraction,upper=1.,level=gloss,other=raw.get("region",""))
        if kind == "relative_pose":
            object_fields(raw,{"kind","subject","frame","position","quaternion","position_tolerance","angle_tolerance"},"relative pose")
            subject=raw.get("subject");frame=raw.get("frame")
            if not isinstance(subject,str) or not subject or not isinstance(frame,str) or not frame or frame=="world":raise ValueError("relative pose requires two bodies")
            position=vector(raw.get("position"),3,"position");quaternion=vector(raw.get("quaternion"),4,"quaternion")
            if abs(sum(v*v for v in quaternion)-1)>1e-6:raise ValueError("quaternion must be normalized")
            return cls(kind,subject=subject,frame=frame,position=position,quaternion=quaternion,
                       position_tolerance=number(raw.get("position_tolerance"),"position tolerance",nonnegative=True),
                       angle_tolerance=number(raw.get("angle_tolerance"),"angle tolerance",nonnegative=True))
        if kind == "python":
            from ars.base.contracts.agent.goal_source import validate
            object_fields(raw,{"kind","statement","obvious","source"},"python goal")
            for name in ("statement","obvious"):
                text=raw.get(name)
                if not isinstance(text,str) or not text.strip() or "\n" in text.strip():
                    raise ValueError(f"python goal {name} must be one plain-language sentence")
            validate(raw.get("source"))
            return cls(kind,source=raw["source"],statement=raw["statement"].strip(),obvious=raw["obvious"].strip())
        if kind == "display_text":
            object_fields(raw,{"kind","subject","text"},"display text")
            subject,text=raw.get("subject"),raw.get("text")
            identifier(subject)
            if not isinstance(text,str) or not text or len(text)>256 or text!=text.upper() or "\b" in text:
                raise ValueError("display text: give the expected text, 1 to 256 characters as the display draws them (upper case)")
            return cls(kind,subject=subject,other=text,lower=1.,upper=1.)
        if kind not in MEASURE_KINDS:raise ValueError(f"unsupported goal: {kind!r}")
        if kind in EXTRA_FIELDS:return cls._parse_extra(raw)
        allowed={"kind","subject","lower","upper"}
        if kind not in UNINDEXED_KINDS:allowed.add("index")
        if kind == "particle_set_axis":allowed.update(("frame","stat"))
        if kind == "particle_set_distance":allowed.add("other")
        if kind == "liquid_volume":allowed.add("container")
        if kind == "film_state":allowed.add("metric")
        if kind in ("surface_pattern", "surface_canvas"):allowed.add("metric")
        if kind == "object_link_axis":allowed.update(("frame","axis"))
        object_fields(raw,allowed,"measure")
        subject=raw.get("subject")
        if not isinstance(subject,str) or not subject:raise ValueError("goal subject is required")
        index=0 if kind in UNINDEXED_KINDS else raw.get("index")
        if type(index) is not int or index<0 or (kind in {"body_axis","object_link_axis","particle_set_axis"} and index>2):raise ValueError("invalid goal index")
        lower,upper=_bounds(raw)
        frame=raw.get("frame","world");axis=raw.get("axis")
        if not isinstance(frame,str) or not frame:raise ValueError("goal frame required")
        if axis is not None and (type(axis) is not int or axis not in (0,1,2)):raise ValueError("invalid local axis")
        stat=raw.get("stat","mean");other=raw.get("container" if kind=="liquid_volume" else "metric" if kind in ("film_state","surface_pattern","surface_canvas") else "other","")
        if stat not in {"mean","min","max","extent"}:raise ValueError("invalid particle statistic")
        if kind=="particle_set_distance" and (not isinstance(other,str) or not other):raise ValueError("other particle set required")
        if kind=="liquid_volume" and (not isinstance(other,str) or not other):raise ValueError("liquid container required")
        if kind=="film_state":
            from ars.base.contracts.scene.cloth_uipc import FILM_METRICS
            if other not in FILM_METRICS:raise ValueError(f"film_state metric must be one of {FILM_METRICS}")
        if kind=="surface_pattern" and other not in SURFACE_PATTERN_METRICS:raise ValueError(f"invalid surface_pattern metric: {other!r}")
        if kind=="surface_canvas":
            from ars.base.contracts.scene.writing import SURFACE_CANVAS_METRICS
            if other not in SURFACE_CANVAS_METRICS:raise ValueError(f"invalid surface_canvas metric: {other!r}")
        return cls(kind,subject=subject,index=index,lower=lower,upper=upper,frame=frame,axis=axis,stat=stat,other=other)

    @classmethod
    def _parse_extra(cls, raw):
        """A base.tasks.measures leaf: its EXTRA_FIELDS, each checked here (the message names the kind and field)."""
        kind=raw["kind"];required,optional=EXTRA_FIELDS[kind]
        object_fields(raw,{"kind","subject","lower","upper"}|required|optional,kind)
        missing=sorted(k for k in required if k not in raw)
        if missing:raise ValueError(f"{kind} requires {', '.join(missing)}")
        subject=raw.get("subject")
        spatial=kind in REGION_KINDS or kind=="mixing_index"
        if spatial:subject=_members(subject)
        elif not isinstance(subject,str) or not subject:raise ValueError("goal subject is required")
        targets=_names(raw.get("targets",[]),"targets")
        if subject in targets or "targets" in raw and ("other" in raw or not targets):
            raise ValueError("give nonempty targets distinct from the working body, or omit targets for any contact")
        lower,upper=_bounds(raw)
        index=raw.get("index",-1);top=1 if kind in ("rod_end","sheet_outline") else 16 if kind=="crease_angle" else 2
        if "index" in raw and (type(index) is not int or not 0<=index<=top):raise ValueError(f"{kind} index must be an integer 0..{top}")
        axis=raw.get("axis")
        if axis is not None and (type(axis) is not int or axis not in (0,1,2)):raise ValueError(f"{kind} axis must be 0, 1 or 2")
        if kind in REGION_KINDS:stats,default_stat=("fraction","count"),"fraction"
        elif kind=="beanbag_shape":stats,default_stat=("x","y","z","loft","dent","rim","drape","leaks","penetration"),"mean"
        elif kind=="body_speed":stats,default_stat=("linear","angular"),"linear"
        elif kind=="crease_angle":stats,default_stat=("max","min","mean"),"max"
        elif kind=="fold_line_error":stats,default_stat=("max","straightness"),"max"
        elif kind=="fold_alignment":stats,default_stat=("max","mean"),"max"
        elif kind=="sheet_layers":stats,default_stat=("max","median"),"max"
        elif kind=="sheet_flatness":stats,default_stat=("height","thickness","rms","panel","panel_rms"),"height"
        elif kind=="sheet_outline":stats,default_stat=("rectangularity","extent","aspect","coverage","diagonal","bbox_volume"),"rectangularity"
        else:stats,default_stat=("mean","min","max"),"mean"
        stat=raw.get("stat",default_stat)
        if stat not in stats:raise ValueError(f"{kind} stat must be {' or '.join(stats)}")
        if "index" in raw and "stat" in raw and kind=="cut_angle":raise ValueError("cut_angle takes index (one cut) or stat (over every cut), not both")
        if kind=="sheet_outline" and "index" in raw and stat!="extent":raise ValueError("sheet_outline index applies only to stat='extent'")
        frame=raw.get("frame","rest" if kind in ("fold_line_error","fold_alignment") else "world");other=raw.get("other","")
        if not isinstance(frame,str) or not frame:raise ValueError(f"{kind} frame must be 'world' or a body")
        if kind=="mixing_index":other=_members(other)
        elif kind in ("crease_angle","fold_line_error"):
            if other not in ("","valley","mountain"):raise ValueError(f"{kind} other must be 'valley' or 'mountain'")
        elif not isinstance(other,str) or "other" in raw and not other:raise ValueError(f"{kind} other must be a nonempty name")
        if kind=="contact_force" and other:
            targets=(other,)
            other=""
        points=raw.get("points",[])
        min_pts=2 if kind in ("rod_path","fold_line_error","fold_alignment","crease_angle") else 1
        if not isinstance(points,list) or "points" in raw and len(points)<min_pts:
            raise ValueError(f"{kind} points must be a list of {'two or more' if min_pts==2 else 'one or more'} [x, y, z]")
        if kind in ("fold_line_error","fold_alignment","crease_angle") and "points" in raw and len(points)!=2:
            raise ValueError(f"{kind} points must be exactly two [x, y, z] endpoints of the target fold line")
        points=tuple(vector(p,3,f"{kind} point") for p in points)
        position=vector(raw["position"],3,"position") if "position" in raw else (0.,0.,0.)
        tolerance=number(raw.get("position_tolerance",0.),"position tolerance",positive="position_tolerance" in raw)
        options={key:number(raw[key],key,nonnegative=True,positive=key=="cell_size")
                 for key in ("min_volume","max_volume","min_speed","cell_size") if key in raw}
        if options.get("min_volume",0)>options.get("max_volume",math.inf):
            raise ValueError("min_volume must not exceed max_volume in cubic metres")
        if "from_region" in raw:
            source=raw["from_region"]
            if not isinstance(source,dict):raise ValueError("from_region needs a rest-frame box or cylinder and optional position")
            size={k:v for k,v in source.items() if k not in {"position","axis"}}
            origin=vector(source.get("position",[0,0,0]),3,"from_region position")
            direction=source.get("axis",2 if "cylinder" in size else None)
            if direction is not None and (type(direction) is not int or direction not in (0,1,2)):
                raise ValueError("from_region cylinder axis must be 0, 1 or 2")
            shape=cls._region(dict(source,kind="from_region",region=size))
            options["from_region"]=(shape,origin,direction)
        if kind=="mixing_index":
            if "material" in raw and raw["material"] not in ("particles","pieces","bodies"):
                raise ValueError("omit material to infer member types")
            if "material" in raw:options["material"]=raw["material"]
            if "additional" in raw:
                if not isinstance(raw["additional"],list):raise ValueError("additional must list further mixing groups")
                options["additional"]=tuple(_members(v) for v in raw["additional"])
            labels=[v for group in (subject,other,*options.get("additional",())) for v in group]
            if len(set(labels))!=len(labels):raise ValueError("mixing_index requires disjoint member groups")
            if "grid" in raw:
                grid=raw["grid"]
                if "cell_size" in raw:raise ValueError("give cell_size in metres or grid counts, not both")
                if not isinstance(grid,list) or len(grid)!=3 or any(type(n) is not int or n<1 for n in grid) or max(grid)==1:
                    raise ValueError("mixing_index grid needs three positive integer bin counts with at least two cells")
                options["grid"]=tuple(grid)
        if spatial or kind=="contact_time":
            for bound in (lower,upper):
                if bound is None:continue
                if stat=="count" and not bound.is_integer():raise ValueError(f"{kind} count requires integer bounds")
                if bound<0 or ((stat=="fraction" or kind=="mixing_index") and bound>1):
                    raise ValueError(f"{kind} needs nonnegative bounds (fractions and mixing index in [0,1])")
        region=cls._region(raw) if "region" in raw else ()
        if region:axis=2 if region[0]=="cylinder" and axis is None else axis
        return cls(kind,subject=subject,index=index,lower=lower,upper=upper,frame=frame,axis=axis,stat=stat,other=other,
                   targets=targets,**options,
                   points=points,position=position,position_tolerance=tolerance,region=region)

    @staticmethod
    def _region(raw):
        """("box", hx, hy, hz) from {"box": [hx, hy, hz]} (half extents) or ("cylinder", r, h) from {"cylinder":
        [radius, half_height]} (about the frame axis `axis`, default 2); sizes in the frame's units, as position."""
        kind=raw["kind"];region=raw["region"]
        if isinstance(region,str) and region:
            if any(k in raw for k in ("frame","axis","position")):
                raise ValueError("a named container supplies its own frame, position and orientation")
            return ("named",region)
        if not isinstance(region,dict) or len(region)!=1 or next(iter(region)) not in ("box","cylinder"):
            raise ValueError(f'{kind} region must be {{"box": [hx, hy, hz]}} or {{"cylinder": [radius, half_height]}}')
        shape,size=next(iter(region.items()))
        size=vector(size,3 if shape=="box" else 2,f"{kind} {shape} size")
        if any(not v>0 for v in size):raise ValueError(f"{kind} {shape} sizes must be positive")
        if shape=="box" and "axis" in raw:raise ValueError(f"{kind} axis applies to a cylinder region only")
        return (shape,*size)

    def uses_contacts(self):
        return self.kind in ('contact_force', 'contact_time', 'contact_patch_area') or any(c.uses_contacts() for c in self.of)

    def references(self,path="goal"):
        """(path, field, role, name, leaf) of every leaf reference; role is a GOAL_REFERENCE_FORMS key."""
        for i,child in enumerate(self.of):yield from child.references(f"{path}.of[{i}]")
        if not self.of:
            for field, role, name in leaf_references(self.to_dict()):
                yield path, field, role, name, self

    def check(self,scene,bodies=None,joints=None,path="goal",*,joint_types):
        """Every bad reference, one readable message per (role, name, problem) naming the leaf paths, the rule and the
        scene's names. With compiled `bodies`/`joints` labels, well-formed links and joints must also resolve as the
        evaluator resolves them."""
        from ars.base.contracts.scene.rules import resolve
        scene_bodies=[b.name for b in scene.bodies]
        objects=[o.name for o in scene.objects];robots=[r.name for r in scene.model_robots]
        effectors={r.effector_id:len(r.definition.joints) for r in scene.robots}
        problems={}
        for where,field,role,name,leaf in self.references(path):
            instance=name.split("/",1)[0]
            why=None
            if role=="member":
                if instance in particle_entities(scene):
                    role="particle set"
                elif name in {c.name for c in scene.cuttables}:role="cuttable"
                elif name in objects+robots:continue
                else:role="body"
            if role=="surface":
                surface=next((s for s in scene.contaminated_surfaces if s["name"]==name),None)
                if surface is None or leaf.other and leaf.other not in surface.get("regions",{}):why="unknown surface or region"
                elif leaf.kind=="surface_polished" and "polish" not in surface:why="surface has no polish"
            elif role=="cuttable":
                root, sep, piece = name.partition("/")
                # Cuttable objects take every cut leaf but piece_length; cuttable cables (base.contracts.scene.cables)
                # take piece_count and piece_length.
                roots={s.name for s in scene.cuttables} if leaf.kind!="piece_length" else set()
                if leaf.kind in {"piece_count","piece_length"}:roots|={c.name for c in scene.cables if c.cuttable}
                if root not in roots or (leaf.kind in CUTTABLE_ROOT_KINDS and sep) or (sep and not (piece.isascii() and piece.isdecimal() and not piece.startswith("0"))):
                    why="unknown cuttable object or piece"
            elif role=="contact body":
                instances=objects+robots+[r.name for r in scene.robots if hasattr(r,"name")]+[c.name for c in scene.cuttables]
                if not (name=="world" or name in scene_bodies or name in instances or "/" in name and instance in instances):
                    why="use a rigid body, instance or world; particles and deformables cannot be contact targets"
            elif role=="rod":
                rods=[r.name for r in scene.rods];cables=[c.name for c in scene.cables]
                if name not in rods+cables:why="no such rod or cable"
                elif leaf.kind=="rod_twist" and name not in rods:why="a cable simulates no torsion; rod_twist needs a scene rod"
            elif role=="particle set":
                entity,sep,selection=name.partition("/")
                owner=particle_entities(scene).get(entity)
                if owner is None or (sep and selection!="all" and selection not in {s.name for s in getattr(owner,"sets",())}):
                    why="unknown particle entity or set"
                elif leaf.kind=="indentation" and owner in scene.particles and (owner.fill.deferred or _particle_lifecycle(scene)):
                    why="indentation compares each particle with its start, and this entry emits or removes particles"
            elif role=="thermal node":
                if not scene.thermal or name not in {n.name for n in scene.thermal.nodes}:why="unknown thermal node"
            elif role=="object state":
                if name not in object_state_names(scene):why="no such object state"
            elif role=="filled_shell":
                if name not in [p.name for p in scene.particles if p.material=="filled_shell"]:why="no such filled shell"
            elif role=="liquid":
                names = [p.name for p in scene.particles if p.material!="filled_shell"]
                if getattr(scene, 'porous_bath', None):
                    names.append(scene.porous_bath.liquid.name)
                if name not in names:why="no such liquid"
            elif role=="liquid container":
                shell = scene.cloth_uipc and scene.particles and leaf.kind == "liquid_volume" and name == scene.cloth_uipc.liquid_shell
                if not shell and name not in liquid_containers(scene,leaf.subject) and not (scene.particles and name in ("spilled", "in_flight")):why="not a liquid container"
            elif role=="surface fluid":
                if name not in surface_fluid_names(scene):why="no such surface fluid"
            elif role=="surface canvas":
                if name not in surface_canvas_names(scene):why="no such surface canvas"
            elif role=="key display":
                if name not in key_display_names(scene):why="no such key display"
            elif role=="film":
                films=[f.name for f in (scene.cloth_uipc.films if scene.cloth_uipc else ())]
                if name not in films:why="no such adhered film"
            elif role=="sheet":
                sheets=[c.name for c in scene.cloth_uipc.cloths] if scene.cloth_uipc else []
                if name not in sheets:why="unknown cloth_uipc sheet"
            elif role=="stitch metric":
                thread,sep,metric=name.partition("/")
                if thread not in stitch_threads(scene) or metric not in STITCH_METRICS:why="unknown thread or stitch metric"
            elif role=="effector":
                if name not in effectors:why="no such effector"
                elif leaf.index>=effectors[name]:why=f"joint index {leaf.index} >= its {effectors[name]} joints"
            elif role=="particle body" and not (scene.particles and scene.particle_options.coupling=="two_way"):
                why="particle_load reads two-way particle forces: set particle_options.coupling to 'two_way'"
            elif not (role in ("body","particle body") and name in scene_bodies or "/" in name and instance in (objects+robots if role in ("body","particle body") else objects)):
                part="link" if role in ("body","particle body") else "joint"
                why=(f"{name!r} is an instance, not a {part}; name one of its {part}s as '{name}/<{part}>'"
                     if name in objects+robots else "not of that form")
            elif (bodies if role in ("body","particle body") else joints) is not None:
                try:
                    index=resolve(bodies if role in ("body","particle body") else joints,name)
                    if leaf.kind in {"object_joint_velocity", "button_sequence"} and joint_types[index] not in {"REVOLUTE","PRISMATIC"}:
                        why=f"{leaf.kind} requires a hinge or slide"
                except ValueError as exc:why=str(exc)
            if why:problems.setdefault((role,name,why),[]).append(f"{where}.{field}")
        messages=[]
        for (role,name,why),where in problems.items():
            known=(f"scene bodies {scene_bodies}, objects {objects}, robots {robots}" if role in ("body","particle body") else
                   f"surfaces {[s['name'] for s in scene.contaminated_surfaces]}" if role=="surface" else
                   f"objects {objects}" if role=="object joint" else
                   f"object states {object_state_names(scene)}" if role=="object state" else
                   f"liquids {[p.name for p in scene.particles]}" if role=="liquid" else
                   f"liquid containers {liquid_containers(scene)}" if role=="liquid container" else
                   f"films {[f.name for f in (scene.cloth_uipc.films if scene.cloth_uipc else ())]}" if role=="film" else
                   f"surface fluids {surface_fluid_names(scene)}" if role=="surface fluid" else
                   f"bodies {scene_bodies}, objects {objects}, robots {robots}, cuttables {[c.name for c in scene.cuttables]}" if role=="contact body" else
                   f"threads {stitch_threads(scene)}" if role=="stitch metric" else
                   f"rods {[r.name for r in scene.rods]}, cables {[c.name for c in scene.cables]}" if role=="rod" else
                   f"particle entities {list(particle_entities(scene))}" if role=="particle set" else
                   f"cuttable objects {[c.name for c in scene.cuttables]}, cuttable cables {[c.name for c in scene.cables if c.cuttable]}" if role=="cuttable" else f"effectors {sorted(effectors)}")
            shown=", ".join(where[:3])+(f" and {len(where)-3} more" if len(where)>3 else "")
            messages.append(f"unknown goal {role} {name!r} at {shown}: {why}. A Goal {role} is {GOAL_REFERENCE_FORMS[role]}; "
                            f"this scene has {known} (refs/motion.md#privileged-plan-and-goals)")
        return messages

    def bind(self,scene):
        errors=self.check(scene,joint_types=())
        if errors:raise GoalReferenceError("; ".join(errors))
