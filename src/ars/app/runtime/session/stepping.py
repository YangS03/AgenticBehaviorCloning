"""CommandService.advance_steps: the one entry point that advances physics by control steps (batch step, paced
runner, continuous play, motions). Recording samples, TCP/joint profiles and agent step watchers run here."""
import time

from ars.app.runtime.control.timed_motion import goals_of


def advance_steps(service, count):
    """Advance `count` control steps; a watcher's stop rule (service.watch) ends them early: its reason, else None."""
    started = time.perf_counter()
    timer = _cuda_timer(service)
    begin = timer.record() if timer is not None else None
    start = service.execution.step_count
    reason = None
    watch = service.watch if service.watch.active else None
    before_rules = getattr(service.execution, 'rule_events', None)
    # Recording observes simulation boundaries, independently of display publication or pacing.
    profiles = [(instance, goal) for instance, group in service._tcp_goals.items()
                for goal in goals_of(group) if 'profile' in goal]
    goal_step = service.goal_step
    if service.step_sample is None and not profiles and watch is None and goal_step is None:
        service.execution.step(count)
    elif service.step_sample is None and not profiles and goal_step is None:
        # Whole runs of steps up to the next step any watcher samples at.
        while reason is None and service.execution.step_count-start<count:
            service.execution.step(min(watch.steps_to_due(),count-(service.execution.step_count-start)))
            reason=watch.after_step()
    else:
        for _ in range(count):
            for instance, goal in profiles:
                profile = goal.get('profile')
                if profile is None:continue
                tick = service.execution.step_count + 1 - profile['start_step']
                if 'axes' in profile:
                    from ars.world.robots.joint_profile import transit_sample
                    values = {a:transit_sample(axis,goal['inputs'][a],tick) for a,axis in profile['axes'].items()}
                else:  # Rest-to-rest profiles in saved checkpoints.
                    u = min(1., tick / profile['steps'])
                    fraction = u**3 * (10 + u*(-15 + 6*u))
                    values = {a:q + fraction*(goal['inputs'][a]-q) for a,q in profile['start'].items()}
                service.execution.robots.set_actuator_controls(instance, values, generation=goal['generation'])
                if tick >= profile['steps']:del goal['profile']
            service.execution.step(1)
            if service.step_sample is not None:service.step_sample()
            if goal_step is not None and goal_step():
                reason="pause"
                break
            if watch is not None:
                reason=watch.after_step()
                if reason is not None:break
    if service.profile is not None:
        service.profile['steps'] += service.execution.step_count-start
        if timer is None:service.profile['step_s'] += time.perf_counter() - started
        else:timer.finish(begin)
    if before_rules is not None and service.execution.rule_events != before_rules and not service.checkpoints:
        service.history.boundary('rule release')
    return reason


class CudaStepTimer:
    """Run profile step time on a CUDA execution without waiting for the device. Steps are asynchronous launches (a
    captured graph returns at once), so a call's step time is the device span between two timing events recorded
    around it: from the device reaching the call (an idle device waits there for the launches) to its last step
    finishing. Host wall time is not added: a launch that blocks on a full queue is waiting for earlier calls, which
    their own spans count. A pair is read once the device has passed it: at the next call, or when the worker settles
    the profile before writing the manifest."""

    def __init__(self, device, profile):
        import warp as wp
        self.wp, self.device, self.profile = wp, device, profile
        self.pending, self.free = [], []

    def record(self):
        event = self.free.pop() if self.free else self.wp.Event(self.device, enable_timing=True)
        self.wp.get_stream(self.device).record_event(event)
        return event

    def finish(self, begin):
        self.pending.append((begin, self.record()))
        self.settle()

    def settle(self, wait=False):
        while self.pending and (wait or self.pending[0][1].is_complete):
            begin, end = self.pending.pop(0)
            self.profile['step_s'] += self.wp.get_event_elapsed_time(begin, end, synchronize=wait) / 1e3
            self.free += [begin, end]


def _cuda_timer(service):
    if service.profile is None:return None
    timer = getattr(service, 'step_timer', None)
    if timer is None:
        device = getattr(getattr(service.execution, 'model', None), 'device', None)
        if not getattr(device, 'is_cuda', False):return None
        timer = service.step_timer = CudaStepTimer(device, service.profile)
    return timer


def settle_step_time(service):
    """Wait for the steps still on the device and add their time to profile['step_s'] (before the profile is written)."""
    timer = getattr(service, 'step_timer', None)
    if timer is not None:timer.settle(wait=True)
