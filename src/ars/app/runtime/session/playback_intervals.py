"""Playback evidence at owner boundaries; intervals never replay physics."""
import time


class PlaybackIntervals:
    MAX_STEPS = 100

    def __init__(self, service, journal):
        self.service = service
        self.journal = journal
        self.active = None
        self.error = None

    def position(self):
        # sequence = next command sequence: commands with start.sequence <= sequence < finish.sequence
        # ran while the interval was open, each at its receipt's before.step (replay order is
        # (step, sequence)). Control-input commands keep the interval open (commands.INTERVAL_KEEPING).
        e = self.service.execution
        result = dict(generation=e.generation, step=e.step_count, time_s=e.sim_time, sequence=self.service._sequence)
        events = getattr(e, 'rule_events', None)
        if events is not None:result['rule_events'] = events
        return result

    def flush(self, reason, *, failed=False):
        if self.active is None:
            return
        key, start = self.active
        self.journal.finish_interval(key, dict(
            **self.position(), reason=reason, status="FAILED_UNKNOWN" if failed else "COMPLETE",
            executed_steps=self.service.execution.step_count-start["step"],
            elapsed_s=time.monotonic()-start["monotonic"]))
        self.active = None

    def step(self):
        s = self.service
        if self.error:
            raise RuntimeError(self.error)
        if self.active is None:
            start = dict(**self.position(), branch=s.checkpoints.branch if s.checkpoints else None,
                         speed=s.speed, monotonic=time.monotonic())
            self.active = (self.journal.start_interval(start), start)
        events = getattr(s.execution, 'rule_events', None)
        try:
            reason = s.advance_steps(1)
        except BaseException:
            self.error = "automatic physical step failed; new session required"
            self.flush("physics failure", failed=True)
            raise
        if events is not None and s.execution.rule_events != events:
            self.flush('rule release')
        elif s.execution.step_count-self.active[1]["step"] >= self.MAX_STEPS:
            self.flush("periodic boundary")
        return reason
