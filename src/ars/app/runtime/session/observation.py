"""Physical fields shared by worker publications and standalone evaluation."""


class PhysicalObservation:
    def __init__(self):
        self._camera_binding = None

    def read(self, execution, snapshot, articulations):
        boundaries=[]
        if getattr(execution,'particle_spans',()):
            for entity in execution.config.cloths+execution.config.softs:
                for selection in entity.sets:
                    boundaries.append(execution.particle_boundary('inspect',entity.name,selection.name))
        result = dict(snapshot, particle_boundaries=boundaries,
                      environment_version=getattr(execution, 'environment_version', 0),
                      static_poses=execution.static_positions() if hasattr(execution, 'static_positions') else {},
                      rigid_drags=execution.rigid_drag_state() if hasattr(execution, 'rigid_drag_state') else [])
        rig=getattr(getattr(execution,'config',None),'camera_rig',None)
        if rig is not None:
            from ars.world.render.cameras import CameraPoseResolver
            if self._camera_binding is None:self._camera_binding=CameraPoseResolver()
            result['camera_poses']=self._camera_binding.resolve(execution,result['body_q'])
        else:
            self._camera_binding=None
        if articulations is not None:
            result['articulations']=articulations
        # Published only while a link drag is held, so idle state is unchanged.
        body_drag=execution.body_drag_state() if hasattr(execution,'body_drag_state') else None
        if body_drag is not None:result['body_drag']=body_drag
        return result


# Session keys after the snapshot's own, in the order the display bus composes them (base/contracts/protocol/bus.py
# DISPLAY_LAYOUT): the published bytes and the composed channel bytes must stay identical.
SESSION_ORDER = ('worker_session_id', 'playback', 'tcp_goals', 'particle_boundaries', 'history_version', 'set_state',
                 'environment_version', 'checkpoints', 'static_poses', 'rigid_drags', 'camera_poses', 'paced_step',
                 'articulations', 'body_drag')


def session_order(sample):
    """Move the session keys of a published sample behind the snapshot keys, in SESSION_ORDER; returns the sample."""
    tail = {key: sample.pop(key) for key in SESSION_ORDER if key in sample}
    sample.update(tail)
    return sample
