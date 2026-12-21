# SPDX-License-Identifier: Apache-2.0
"""ConfirmQueue: which success candidates a backend's confirm check (for example the cable-tie hold test on a twin of
``slots`` worlds) tests at a check. Fair, unlike taking the first ``slots`` candidate indices: candidates that would
time out before the next check go first, then the ones tested least recently (never tested first), then the oldest
candidates; a tested world moves to the back. So no world index is favoured and a pending candidate is tested before
its episode times out whenever the slots allow it.

Host-side bookkeeping between captured steps (the check itself syncs); all tensors on the env's device."""
import torch

NEVER = -(1 << 62)


class ConfirmQueue:
    def __init__(self, worlds, slots, check_every, device):
        if slots < 1 or check_every < 1:
            raise ValueError('ConfirmQueue: slots and check_every must be positive')
        self.slots, self.check_every = int(slots), int(check_every)
        self.since = torch.full((worlds,), -1, dtype=torch.long, device=device)      # step it became a candidate, -1 none
        self.tested = torch.full((worlds,), NEVER, dtype=torch.long, device=device)  # step of its last test

    def update(self, candidates, step):
        """Record the (W,) bool candidates at policy step ``step``; a world that stops being one leaves the queue."""
        self.since = torch.where(candidates, torch.where(self.since < 0, step, self.since), -1)
        self.tested = torch.where(candidates, self.tested, NEVER)

    def pick(self, steps_left):
        """The worlds (index tensor, at most ``slots``) to test now; ``steps_left`` (W,) policy steps before each world's
        episode times out."""
        queued = torch.nonzero(self.since >= 0).squeeze(1)
        if len(queued) == 0:
            return queued
        order = queued[torch.argsort(self.since[queued], stable=True)]                        # oldest first
        order = order[torch.argsort(self.tested[order], stable=True)]                         # least recently tested
        order = order[torch.argsort((steps_left[order] > self.check_every).long(), stable=True)]  # ending ones first
        return order[:self.slots]

    def tested_at(self, worlds, step):
        """Mark ``worlds`` (index tensor) tested at ``step``: they go to the back of the queue."""
        self.tested[worlds] = step

    def reset(self, mask):
        """Episodes of the (W,) bool mask restarted: their worlds leave the queue."""
        self.since.masked_fill_(mask, -1)
        self.tested.masked_fill_(mask, NEVER)
