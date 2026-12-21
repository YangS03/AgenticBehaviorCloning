"""Trial progress status, shared by every agent trial loop (recon replay, recon agent trials; human2sim wires the same).

A Plateau counts finished trials since the trial loop last made progress and reports it in each failed-trial message.
It is information only: a lack of progress never ends the loop or blocks the stage; the stage budget limits the
total effort.

Each trial gives a score and a gap. The score is the best Goal reward over the trial's samples, in [0, 1] (the
satisfied fraction of the top-level Goal; 1.0 on success), or for a failed trial with ordered plan steps how far along
them it got (agent_workflows_verified/driver/trial.py step_progress: steps reached in order plus the next step's best reward, over the steps
and the final Goal), since a final Goal can stay at one fraction while a long plan advances. The gap is the smallest relative excess of an unmet Goal
predicate that never held (diagnostics.progress), or None. A trial makes progress when its score beats the best score,
or when it ties the best score and its gap is at most (1 - PROGRESS) of the best gap at that score. The gap term lets a
Goal whose reward is a step (one predicate, relative_pose, once, hold_for) count a trial that came closer.
"""

IMPROVEMENT = 1e-9  # a better score must exceed the best by more than float noise
PROGRESS = .2  # the gap must close by at least a fifth of itself: scale-free (units and band widths cancel), above
               # trial-to-trial noise, and closing a gap to 1% takes at most 21 restarts of the count


class Plateau:
    def __init__(self, scores=()):
        """scores: earlier trials' (score, gap) pairs, or bare scores from records written before the gap existed."""
        self.trials, self.score, self.gap, self.best, self.best_gap = 0, None, None, None, None
        self.best_trial, self.since = None, 0
        for score in scores:self.add(*(score if isinstance(score, (tuple, list)) else (score,)))

    def add(self, score, gap=None):
        """Record the next finished trial's score and gap; returns status()."""
        score = float(score)
        if not 0 <= score <= 1:raise ValueError(f'trial score {score} outside [0, 1]')
        if gap is not None and not gap >= 0:raise ValueError(f'trial gap {gap} is not a non-negative number')
        self.trials, self.score, self.gap = self.trials+1, score, gap
        tie = self.best is not None and score >= self.best - IMPROVEMENT
        if self.best is None or score > self.best + IMPROVEMENT:
            progress, self.best, self.best_gap = True, score, gap
        else:
            progress = (tie and None not in (gap, self.best_gap) and self.best_gap > 0
                        and gap <= (1-PROGRESS) * self.best_gap)
            if tie and gap is not None:self.best_gap = gap if self.best_gap is None else min(gap, self.best_gap)
        if progress:
            self.best_trial, self.since = self.trials, 0
        else:
            self.since += 1
        return self.status()

    def status(self):
        return dict(trial=self.trials, score=self.score, gap=self.gap, best_score=self.best, best_gap=self.best_gap,
                    best_trial=self.best_trial, trials_since_best=self.since)


def reward(goal_results):
    """Score of a finished trial from its Goal results (GoalEvaluator verdict as a dict)."""
    return 1. if goal_results.get('success') else float(goal_results.get('reward', 0.))
