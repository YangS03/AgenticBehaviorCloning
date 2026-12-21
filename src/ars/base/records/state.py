"""Save, validate and read (GPU-free) published state files; not an episode reader."""
from ars.base.contracts.validate import read_json, number, object_fields, vector


def validate_state(value):
    if isinstance(value,dict) and value.get("schema")=="ars.host-state.v1":
        from ars.base.records.host_state import validate_host_state
        return validate_host_state(value)
    if isinstance(value, dict) and value.get("schema") == "ars.deformable-topology.v1":
        from ars.base.records.topology import validate_topology
        return validate_topology(value)
    particle_schema = isinstance(value, dict) and value.get('schema') in {'ars.particle-state.v4','ars.robot-particle-state.v1'}
    object_fields(value, ({'particle_sets', 'particle_regions', 'particle_loads', 'surface_fluids', 'particle_flags', 'particle_sinks', 'filled_shells'} if particle_schema else set()) | {"schema", "world_id", "world_count", "generation", "step", "time_s", "config_sha256", "body_names", "free_root_bodies", "rest_supports", "body_q", "body_qd", "identity", "joint_q", "joint_qd", "effectors", "particle_q", "particle_qd", "particle_spans", "effect_q", "rod_spans", "model_robots", "solver", "temperature_k", "thermal_energy_j", "rule_events", "pieces", "piece_shapes", "cut_history", "kerfs", "object_states", "run_health", "effect_health", "surface_state", "surface_canvas", "cloth_uipc", "embroidery", "gas"}, "state")
    if value.get("schema") not in {"ars.rigid-state.v1","ars.articulated-state.v2","ars.world-state.v3","ars.particle-state.v4","ars.rod-state.v5","ars.robot-state.v6","ars.robot-particle-state.v1"}:
        raise ValueError("unsupported state schema; historical episode formats are not P1 state files")
    if value.get("schema")=="ars.robot-particle-state.v1" and any(k in value for k in ("world_count","rod_spans","effectors")):
        raise ValueError("robot-particle state only supports one world with imported robots and particles")
    for key in ("world_id", "generation", "step"):
        if type(value.get(key)) is not int or value[key] < 0:
            raise ValueError(f"invalid {key}")
    if value['schema']=='ars.world-state.v3' or (value['schema']=='ars.robot-state.v6' and 'world_count' in value):
        count=value.get('world_count')
        if type(count) is not int or count<1 or value['world_id']>=count:raise ValueError('invalid world_count')
    elif value["world_id"] != 0:
        raise ValueError("v1/v2 only support world 0")
    if 'rule_events' in value:
        events = value['rule_events']
        if not isinstance(events, list):raise ValueError('rule_events must be a list')
        seen = set()
        for event in events:
            object_fields(event, {'rule_id','step'}, 'rule event')
            name, step = event.get('rule_id'), event.get('step')
            if not isinstance(name,str) or not name or name in seen:raise ValueError('invalid rule id')
            if type(step) is not int or not 1 <= step <= value['step']:raise ValueError('invalid rule step')
            seen.add(name)
    if 'temperature_k' in value:
        for name, kelvin in value['temperature_k'].items():number(kelvin, 'temperature ' + name)
        energy = value['thermal_energy_j']
        object_fields(energy, {'heater', 'ambient_loss', 'stored_change'}, 'thermal_energy_j')
        for key in ('heater', 'ambient_loss', 'stored_change'):number(energy.get(key), key)
    if 'object_states' in value:
        states = value['object_states']
        if not isinstance(states, dict) or any(not isinstance(k, str) or not k for k in states):raise ValueError('invalid object_states')
        for name, scalar in states.items():number(scalar, 'object state ' + name)
    number(value.get("time_s"), "time_s", nonnegative=True)
    names = value.get("body_names")
    if not isinstance(names, list) or (not names and value["schema"]!="ars.particle-state.v4" and "gas" not in value) or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        raise ValueError("invalid body_names")
    if 'free_root_bodies' in value:
        roots = value['free_root_bodies']
        if not isinstance(roots, list) or any(type(i) is not int or not 0 <= i < len(names) for i in roots):
            raise ValueError('invalid free_root_bodies')
    for field, width in (("body_q", 7), ("body_qd", 6)):
        rows = value.get(field)
        if not isinstance(rows, list) or len(rows) != len(names):
            raise ValueError(f"{field}: mismatched body count")
        for row in rows:
            vector(row, width, field)
    if value["schema"] in {"ars.robot-state.v6","ars.robot-particle-state.v1"}:
        if value.get("solver") != "mujoco" or not isinstance(value.get("model_robots"), list) or not value["model_robots"]:
            raise ValueError("invalid imported robot state")
        for field in ("joint_q","joint_qd"):
            if not isinstance(value.get(field), list):
                raise ValueError("missing model joint state")
            for item in value[field]:number(item, field)
        seen = set()
        for robot in value["model_robots"]:
            object_fields(robot, {"instance","model_sha256","source_revision","coordinates","dofs","actuators","inputs","control_semantics","base_mode","base_pose","base_twist","base_odometry","odometry_twist","support_class"}, "model state")
            name = robot.get("instance")
            if not isinstance(name,str) or not name or name in seen:raise ValueError("invalid model instance")
            seen.add(name)
            import re
            for key, pattern in (("model_sha256", "[0-9a-f]{64}"), ("source_revision", "(?:[0-9a-f]{40}|[0-9a-f]{64})")):
                if not re.fullmatch(pattern,robot.get(key,"")):raise ValueError("invalid model identity")
            for key,field in (("coordinates","joint_q"),("dofs","joint_qd")):
                indices = robot.get(key)
                if not isinstance(indices,dict) or any(type(i) is not int or not 0 <= i < len(value[field]) for i in indices.values()):
                    raise ValueError("invalid model indices")
            if not isinstance(robot.get("actuators"),dict) or set(robot["actuators"]) != set(robot.get("inputs",{})):
                raise ValueError("invalid actuator state")
            for v in robot["inputs"].values():number(v,"actuator input")
    if particle_schema:
        positions=value.get('particle_q');velocities=value.get('particle_qd');spans=value.get('particle_spans')
        if not isinstance(positions,list) or not positions or not isinstance(velocities,list) or len(positions)!=len(velocities):raise ValueError('invalid particles')
        for row in positions+velocities:vector(row,3,'particle')
        if not isinstance(spans,list) or not spans:raise ValueError('missing particle spans')
        previous=0;bounds={}
        for span in spans:
            object_fields(span,{'name','start','end'},'particle span')
            name=span.get('name');start=span.get('start');end=span.get('end')
            if not isinstance(name,str) or not name or name in bounds or type(start) is not int or type(end) is not int or start!=previous or not start<end<=len(positions):raise ValueError('invalid particle span')
            previous=end;bounds[name]=(start,end)
        if previous!=len(positions):raise ValueError('particle spans must cover the state')
        sets=value.get('particle_sets',{})
        if not isinstance(sets,dict):raise ValueError('invalid particle sets')
        for key,indices in sets.items():
            entity,_,selection=key.partition('/')
            if entity not in bounds or not selection:raise ValueError('invalid particle set name')
            start,end=bounds[entity]
            if not isinstance(indices,list) or not indices or any(type(i) is not int or not start<=i<end for i in indices) or len(set(indices))!=len(indices):
                raise ValueError('invalid particle set indices')
    if value['schema']=='ars.rod-state.v5':
        for key in ('joint_q','joint_qd'):
            if not isinstance(value.get(key),list):raise ValueError(f'missing {key}')
            for v in value[key]:number(v,key)
        spans=value.get('rod_spans')
        if not isinstance(spans,list) or not spans:raise ValueError('missing rod spans')
        previous=0;seen=set()
        for span in spans:
            object_fields(span,{'name','start','end'},'rod span')
            name=span.get('name');start=span.get('start');end=span.get('end')
            if not isinstance(name,str) or not name or name in seen or type(start) is not int or type(end) is not int or start!=previous or not start<end<=len(names):raise ValueError('invalid rod span')
            previous=end;seen.add(name)
        if previous!=len(names):raise ValueError('rod spans must cover the state')
    import re
    if not isinstance(value.get("config_sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", value["config_sha256"]):
        raise ValueError("invalid config_sha256")
    if value["schema"] in {"ars.articulated-state.v2","ars.world-state.v3"}:
        for key in ("joint_q","joint_qd"):
            values=value.get(key)
            if not isinstance(values,list):raise ValueError(f"missing {key}")
            for v in values:number(v,key)
        effectors=value.get("effectors")
        if not isinstance(effectors,list) or (not effectors and value["schema"]=="ars.articulated-state.v2"):raise ValueError("missing effectors")
        seen=set()
        for item in effectors:
            object_fields(item,{"id","coordinates","dofs","target_indices","targets"},"effector")
            identifier=item.get("id")
            if not isinstance(identifier,str) or not identifier or identifier in seen:raise ValueError("invalid effector ID")
            seen.add(identifier)
            coords=item.get("coordinates");dofs=item.get("dofs");targets=item.get("targets")
            if not all(isinstance(v,list) for v in (coords,dofs,targets)) or not coords or len(coords)!=len(dofs) or len(coords)!=len(targets):raise ValueError("invalid effector shape")
            for indices,field in ((coords,"joint_q"),(dofs,"joint_qd")):
                if len(set(indices))!=len(indices) or any(type(i) is not int or i<0 or i>=len(value[field]) for i in indices):raise ValueError("invalid joint index")
            slots=item.get("target_indices")
            if not isinstance(slots,list) or len(slots)!=len(coords) or any(type(i) is not int or i<0 for i in slots) or len(set(slots))!=len(slots):raise ValueError("invalid target indices")
            for v in targets:number(v,"target")
    return value


def save_state(context, name, state):
    validate_state(state)
    return context.write(name, {**state, "identity": context.identity()})


def read_state(path):
    return validate_state(read_json(path))
