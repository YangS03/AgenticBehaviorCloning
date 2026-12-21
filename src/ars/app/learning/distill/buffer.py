"""On-GPU frame ring with delayed episode commit.

Every collection step writes one frame per world (``add``), so the frame of world w one step earlier sits exactly
``worlds`` slots back; a frame's history of H frames is found by that stride, stopping at its episode start (earlier
history slots repeat the episode's first frame). Frames are written uncommitted; ``end`` commits or drops the frames
of the episodes that just ended (bc keeps successful episodes only), so a sample never mixes in a discarded episode.
Overwritten slots invalidate themselves; ``clear`` empties the ring (a fresh, on-policy buffer). ``add``, ``end`` and
``sample`` stay on the device (no host synchronisation); ``len`` synchronises.
"""
import torch


class FrameRing:
    def __init__(self, capacity, worlds, fields, device):
        """``fields``: {name: (shape tuple, dtype)} of one frame. ``capacity`` frames, rounded down to whole steps."""
        if capacity < worlds:
            raise ValueError('ring capacity must hold at least one step of all worlds')
        self.worlds, self.device = worlds, torch.device(device)
        self.capacity = capacity - capacity % worlds
        self.data = {name: torch.zeros((self.capacity, *shape), dtype=dtype, device=self.device)
                     for name, (shape, dtype) in fields.items()}
        self.episode = torch.full((self.capacity,), -1, dtype=torch.long, device=self.device)   # global episode id
        self.position = torch.zeros(self.capacity, dtype=torch.long, device=self.device)         # step in its episode
        self.valid = torch.zeros(self.capacity, dtype=torch.bool, device=self.device)
        self.head = 0
        self.open = torch.arange(worlds, device=self.device)       # current episode id per world
        self.steps = torch.zeros(worlds, dtype=torch.long, device=self.device)
        self.next_episode = torch.tensor(worlds, device=self.device)

    def add(self, frame):
        """Write one frame per world ({name: (W, ...)}), uncommitted."""
        slots = slice(self.head, self.head + self.worlds)
        for name, value in frame.items():
            self.data[name][slots] = value
        self.episode[slots] = self.open
        self.position[slots] = self.steps
        self.valid[slots] = False
        self.steps += 1
        self.head = (self.head + self.worlds) % self.capacity

    def end(self, done, keep):
        """Close the episodes of ``done`` worlds; commit their frames where ``keep`` (both (W,) bool)."""
        kept = torch.where(done & keep, self.open, -2)                     # -2 matches no frame
        self.valid |= torch.isin(self.episode, kept)
        fresh = self.next_episode + done.long().cumsum(0) - 1
        self.open = torch.where(done, fresh, self.open)
        self.next_episode = self.next_episode + done.long().sum()
        self.steps = torch.where(done, 0, self.steps)

    def restart(self):
        """Every world starts a new episode (after an external reset); open frames are dropped."""
        self.open = self.next_episode + torch.arange(self.worlds, device=self.device)
        self.next_episode = self.next_episode + self.worlds
        self.steps.zero_()

    def clear(self):
        self.valid.zero_()

    def __len__(self):
        return int(self.valid.sum())

    def history(self, index, length):
        """(B, length) slot indices, oldest first, of the frames ending at ``index`` within their episode."""
        back = torch.arange(length - 1, -1, -1, device=self.device)                       # length-1 ... 0
        slots = (index[:, None] - back[None] * self.worlds) % self.capacity
        same = (self.episode[slots] == self.episode[index][:, None]) & (
            self.position[slots] == self.position[index][:, None] - back[None])
        # Contiguous from the newest frame backwards; earlier slots repeat the oldest frame still in the episode.
        good = same.flip(1).cumprod(1).flip(1).bool()
        first = torch.gather(slots, 1, (~good).sum(1, keepdim=True).clamp(max=length - 1))
        return torch.where(good, slots, first)

    def sample(self, batch, length, generator=None):
        """{name: (B, length, ...)} histories ending at uniformly drawn committed frames (the ring must hold some)."""
        index = torch.multinomial(self.valid.float(), batch, replacement=True, generator=generator)
        slots = self.history(index, length)
        return {name: value[slots] for name, value in self.data.items()}
