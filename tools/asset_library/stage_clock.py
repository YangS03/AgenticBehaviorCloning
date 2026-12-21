"""Linux wall timers survive native calls. The parent reads the journal on worker exit."""
import json
import signal
import time

from harvest import atomic

LIMITS = {'package':12, 'process':55, 'collision':30, 'infer':10, 'validate':20,
          'scene':10, 'drop':10, 'render':45, 'present':60}


class Clock:
    def __init__(self, folder, scale=1, elapsed=0):
        self.file = folder/'stage.json'
        self.scale = scale
        self.started = time.monotonic()-elapsed
        self.stage = None
        self.seconds = {}

    def enter(self, stage):
        now = time.monotonic()
        if self.stage:
            self.seconds[self.stage] = self.seconds.get(self.stage,0.) + now-self.since
        self.stage, self.since = stage, now
        if stage:
            scale = 1 if stage in ('collision','infer') else self.scale
            budget = LIMITS[stage]*scale-self.seconds.get(stage,0.)
            if stage != 'present':
                budget = min(budget, 60*self.scale-(now-self.started))
            atomic(self.file,json.dumps(dict(stage=stage,since=now,seconds=self.seconds,budget=max(0.,budget))))
            signal.setitimer(signal.ITIMER_REAL, max(.000001,now+budget-time.monotonic()))
        else:
            signal.setitimer(signal.ITIMER_REAL, 0)
