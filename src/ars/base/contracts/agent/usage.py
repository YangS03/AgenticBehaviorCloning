"""Agent token usage charged against token budget limits, and backend outages left out of wall time."""
import time

USAGE_FIELDS = ('input', 'cached_input', 'output')


def charged_tokens(usage):
    """Tokens a Codex usage `{input, cached_input, output}` charges against token limits: output only. Input, cached or not, never counts; usage records keep the raw fields for reporting."""
    return usage.get('output') or 0


class Outages:
    """Spans [start, end] (monotonic s) while the agent backend retries a lost connection: not counted as wall time."""
    def __init__(self):
        self.spans = []

    def mark(self, down):
        """Open (`down`) or close the current outage."""
        now, open_ = time.monotonic(), bool(self.spans) and self.spans[-1][1] is None
        if down and not open_:
            self.spans.append([now, None])
        elif not down and open_:
            self.spans[-1][1] = now

    def seconds(self):
        now = time.monotonic()
        return sum((end or now) - start for start, end in self.spans)
