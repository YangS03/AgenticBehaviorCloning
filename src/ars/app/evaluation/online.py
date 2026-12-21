"""Published-sample evaluation without worker, clock or editor access."""
from ars.base.tasks.goals import GoalEvaluator, finite
from ars.base.tasks.definition import Budgets


VERDICT_FIELD_TAGS = {"done": "meta", "success": "meta", "reason": "meta", "coord": "meta"}


class OnlineEvaluator:
    def __init__(self, goal, *, budgets=None, articulations=None):
        self.evaluator=GoalEvaluator(goal)
        self.budgets=budgets if budgets is not None else Budgets()
        self.articulations=articulations
        self.reset()

    def reset(self):
        self.evaluator.reset()
        self.goal_results={}
        self._identity=None;self._last_step=-1;self._terminal=None

    def seed(self, samples, *, terminal=False, settled=None):
        """A segment trial restored from a checkpoint: feed the source trial's samples up to the restore boundary into
        the Goal latches (ordered and held predicates continue where they were) and leave the worker identity unset,
        so the restored worker's samples (new session, new generation) continue this evaluation. Call after reset()."""
        for sample in samples:
            if terminal:
                self._identity = None
                self(sample)
                continue
            state = sample if self.articulations is None else {**sample, 'articulations': self.articulations}
            self.goal_results = self.evaluator(state).metrics
            if settled is not None:settled.observe(sample,self.goal_results)
            self._last_step = sample['step']
        self._identity = None

    def __call__(self, sample, *, usage=None, is_finite=None):
        """is_finite: finite(sample) when the caller has it already; it reads every particle."""
        coord={k:sample[k] for k in ('worker_session_id','generation','step')}
        identity=(coord['worker_session_id'],coord['generation'])
        if self._identity is not None and identity!=self._identity:
            raise ValueError('new worker/generation requires evaluator reset')
        if coord['step']<self._last_step:raise ValueError('samples must be ordered')
        self._identity=identity;self._last_step=coord['step']
        if self._terminal is not None:return {**self._terminal,'coord':dict(self._terminal['coord'])}
        state=sample if self.articulations is None else {**sample,'articulations':self.articulations}
        usage={**(usage or {})}
        usage.setdefault('sim_steps',coord['step'])
        success=False
        if not (finite(state) if is_finite is None else is_finite):reason='diverged'
        else:
            evaluated=self.evaluator(state)
            self.goal_results=evaluated.metrics
            success=bool(evaluated.success)
            exhausted=self.budgets.exhausted(usage)
            reason='success' if success else 'budget:'+exhausted if exhausted else ''
        verdict=dict(done=bool(reason),success=success,reason=reason,coord=coord)
        if verdict['done']:self._terminal={**verdict,'coord':dict(coord)}
        return verdict
