"""Command classes of ``CommandService`` (commands.py): unrecorded reads, interval-keeping commands, SimBus counter
classes."""


# Reads that change nothing: served on the owner thread but never recorded (no journal row,
# no receipt file, no request_id reservation). State carries `history_version` for them;
# `joint_torques` is computed from the solver data at read time (ars.world.physics.probes.joint_torques), never per step.
UNRECORDED_READS=frozenset({'watch','checkpoint_save','history','joint_torques','surface_state','contact_forces','hand_contacts','contact_overrides','cloth_state','base_velocity','motors','robot_model','robot_files','robot_fk','robot_ik','grasp_synthesize','hand_ik','frame_tree'})
# Queries keep the open playback interval, as do commands that only change control inputs: the
# interval stays open across them and each receipt's before/after step plus the journal sequence
# order them inside it. Everything else (play/pause/step/reset/restore/undo, state writes,
# transaction begin/end) closes the interval first.
INTERVAL_KEEPING=frozenset({'watch','status','result','history','checkpoint_query','checkpoint_capabilities',
    'snapshot','host_state','host_contacts','observe_cameras','observe_designated_cameras','observe_lidar','penetration','particle_boundary',
    'interaction_update','tcp_target','actuators','targets','enable_motors','rigid_drag','move_particles','articulation_info','joint_torques','surface_state','contact_forces','hand_contacts','contact_overrides','cloth_state','base_velocity','motors','robot_model','robot_files','robot_fk','robot_ik','grasp_synthesize','hand_ik','frame_tree'})


# SimBus counter classes. The queue is strictly first in, first out: a class never reorders or merges, it only selects counters.
# Worker kinds outside `command` are lifecycle (acquire/release/stop/carry_export) or query (scene/manifest).
COMMAND_CLASS={**dict.fromkeys(('targets','actuators','tcp_target','rigid_drag','body_drag','interaction_update',
                                'move_particles','robot_motion','base_move','controller_run','eval_speed','enable_motors'),'control'),
               **dict.fromkeys(('joint_positions','static_position','scene_carry','pin_particles','release_particles',
                                'ride_particles','release_rigid','release_all_rigids','release_body_drag','undo','redo',
                                'checkpoint_restore','reset','interaction_begin','interaction_end','interaction_abort',
                                'explore_state','set_state'),'edit'),
               **dict.fromkeys(('play','pause','step'),'lifecycle'),
               **dict.fromkeys(('watch','status','snapshot','result','history','articulation_info','penetration','host_state',
                                'host_contacts','particle_boundary','joint_torques','surface_state','contact_forces','hand_contacts','contact_overrides','cloth_state','base_velocity','motors','robot_model','robot_files','robot_fk','robot_ik','grasp_synthesize','hand_ik','frame_tree','observe_cameras','observe_designated_cameras','observe_lidar','checkpoint_query',
                                'checkpoint_capabilities','checkpoint_export','checkpoint_save'),'query')}
WORKER_KIND_CLASS={'acquire':'lifecycle','release':'lifecycle','stop':'lifecycle','carry_export':'lifecycle',
                   'render_refresh':'lifecycle','render_check':'query','scene':'query','manifest':'query'}


def command_class(kind,command=None):
    """SimBus counter class of one worker request (`command` is the ars.command dict for kind 'command')."""
    if kind=='command':return COMMAND_CLASS.get((command or {}).get('name'),'legacy')
    return WORKER_KIND_CLASS.get(kind,'legacy')
