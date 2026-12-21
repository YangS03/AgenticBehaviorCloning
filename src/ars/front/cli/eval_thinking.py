"""The option `thinking_time` of an evaluation: the simulation goes on while the agent thinks.

Off, the clock stands still between two calls. With `wall` or `wall:<factor>`, the time the agent spent between an answer and
its next call, times the factor (1), is simulated before that call is carried out, in whole control ticks, with the robot
holding its last targets. The agent's shell commands count too, as a robot would wait for them. Our own work (rendering,
answering, this catching up) does not: a gap starts when the answer is given. The time before the first call is not simulated.

`tokens:<seconds>` takes the thinking time from the model's output tokens instead, so it does not depend on how fast the service
answers. It runs one call late: Codex reports the tokens of a response only after its calls were answered, so they are simulated
before the first call of the next response, and those of the last response, the one that ends the episode, never are.

These steps use no step budget. A long gap in a scene that runs slower than real time may not be simulated before the tool call
times out: after CATCH_UP_S the call is answered with NOT_YET instead, and the rest is simulated before the next one.
"""
import math
import time

OFF = "off"
CHUNK = 500   # control ticks per request, so that a long gap can be interrupted
CATCH_UP_S = 600   # of a call's time; below the tool timeout of the agents' clients (900 s, terminal.backend.codex)
NOT_YET = ("Not carried out: the simulation is still catching up with the time you spent thinking ({:.0f} s to go). "
           "Send the call again to go on.")


LATE_NOTE = ("each response's output tokens are simulated one call late, before the next response's first call, because they are "
             "reported only after the response's calls were answered; those of the last response are not simulated")


def parse(mode):
    """("wall", factor of the measured time) or ("tokens", seconds per 1000 output tokens); None for off."""
    if mode == OFF:
        return None
    try:
        name, colon, number = mode.partition(":")
        value = float(number) if colon else 1.
    except (AttributeError, ValueError):
        name, colon, value = None, "", 0.
    if name not in ("wall", "tokens") or name == "tokens" and not colon or not 0 < value < math.inf:
        raise ValueError(f"thinking_time must be off, wall, wall:<factor> or "
                         f"tokens:<seconds per 1000 output tokens>, not {mode!r}")
    return name, value


class ThinkingClock:
    now = staticmethod(time.monotonic)

    def __init__(self, mode, hz):
        self.mode, self.hz = mode, hz
        self.kind, self.factor = parse(mode)
        self.output_tokens = lambda: 0   # of the agent so far, as reported; the agent's adapter sets it
        self.tokens = self.reported = 0   # simulated so far; the last report
        self.answered_at = None
        self.shell_s = 0.
        self.part = 0.   # control ticks left over from the last gap: a fraction, or more after `owe`
        self.steps = self.gaps = 0

    def gap(self, arrived):
        """Control ticks to simulate before the call that came at `arrived`; none for a call sent before the last answer."""
        if self.answered_at is None:
            return 0
        if self.kind == "tokens":
            reported = self.output_tokens()
            new = reported - self.reported if reported >= self.reported else reported   # a restarted session counts from 0
            self.reported, self.tokens = reported, self.tokens + new
            seconds = new/1000*self.factor + self.shell_s
        else:
            seconds = (max(0., arrived - self.answered_at) + self.shell_s)*self.factor
        self.shell_s = 0.
        self.gaps += seconds > 0
        ticks = seconds*self.hz + self.part
        whole = math.floor(ticks + 1e-9)
        self.part = ticks - whole
        return whole

    def late(self, arrived):
        return self.now() - arrived >= CATCH_UP_S

    def owe(self, ticks):
        self.part += ticks

    def answered(self, shell_s=0.):
        self.answered_at = self.now()
        self.shell_s += shell_s

    def record(self):
        return dict(mode=self.mode, simulated_s=round(self.steps/self.hz, 6), waiting_steps=self.steps, gaps=self.gaps,
                    **(dict(output_tokens=self.tokens, note=LATE_NOTE) if self.kind == "tokens" else {}))
