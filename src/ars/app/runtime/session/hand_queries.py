"""Worker queries about hands and contacts (CommandService.execute) and the trial's hand-contact sampler.

All read the live scene on the owner thread and change nothing (commands.UNRECORDED_READS)."""

HAND_QUERIES = frozenset({'hand_ik', 'hand_contacts', 'grasp_synthesize', 'contact_forces'})


def hand_query(execution, name, p):
    """Result data of one HAND_QUERIES command with payload `p`."""
    if name == 'hand_ik':
        from ars.world.robots.ik.multi_tip import solve_multi_tip
        return solve_multi_tip(execution, p['instance'], p['targets'], wrist=p.get('wrist'), frame=p.get('frame', 'base'),
                               seed=p.get('seed'), max_joint_delta=p.get('max_joint_delta'),
                               scene_avoidance=bool(p.get('scene_avoidance', False)), ignore_bodies=p.get('ignore_bodies'))
    if name == 'grasp_synthesize':
        from ars.world.physics.probes.grasp_scene import synthesize_for_execution
        return synthesize_for_execution(execution, p)
    from ars.world.physics.probes.contact_forces import read_contact_forces
    from ars.world.physics.probes.hand_contacts import summarize_hand_contacts
    with execution.read_state() as state:
        if name == 'hand_contacts':
            return summarize_hand_contacts(execution, state, instance=p.get('instance'), target_object=p.get('object'),
                                           max_contacts=p['max_contacts'])
        data = read_contact_forces(execution, state, max_contacts=p['max_contacts'])
        if 'robot' in p or 'object' in p:
            hc = summarize_hand_contacts(execution, state, instance=p.get('robot'), target_object=p.get('object'),
                                         raw_sample=data)
            data = dict(data, hand_contacts=hc['robots'])
    return data


def hand_contact_sampler(execution):
    """For a scene with a hand channel: a callable returning the active contact pairs (bodies, count, summed normal
    force) of the last solved step, or None when no valid sample exists; None for scenes without hands."""
    from ars.world.robots.validation import channel_kind
    if not any(channel_kind(k, c) == 'hand' for b in execution.model_bindings
               for k, c in b.semantics.get('channels', {}).items()):
        return None

    def sample():
        from ars.world.physics.probes.contact_forces import read_contact_forces
        with execution.read_state() as state:
            data = read_contact_forces(execution, state, max_contacts=4096)
        if not data.get('sample_valid'):
            return None
        pairs = {}
        for con in data['contacts']:
            if not con.get('constraint_active', True):
                continue
            key = tuple(sorted(s['body'] for s in con['shapes']))
            cnt, frc = pairs.get(key, (0, 0.0))
            pairs[key] = (cnt + 1, frc + abs(con['force_normal_N']))
        return dict(complete=bool(data['complete']),
                    pairs=[[a, b, n, round(float(f), 4)] for (a, b), (n, f) in sorted(pairs.items())])
    return sample
