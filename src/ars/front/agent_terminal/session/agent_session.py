"""One agent session of the editor server's AgentTerminalService (service.py): backend, state, token, tier and
approval bookkeeping."""
import asyncio
import collections
import itertools
import time

from .budget import Budget

# A fresh thread of a session (its policy changed its tool list) starts with its last messages (service.CARRY_TEXT).
CARRY_MESSAGES = 5


class Session:
    """One agent session: its backend, state, token, tier and approval bookkeeping."""
    def __init__(self, number, access):
        self.number = number
        self.access = access
        self.backend = None
        self.state = None
        self.token = None
        self.instructions = None
        self.asks = {}
        # approval id -> (tool, options) of each open ARS dialog.
        self.ask_info = {}
        self.preapproved = {}
        # tool name -> {'tool', 'since'}: writes the user allowed for the rest of this session.
        self.allowed = {}
        # Who started the current turn ('user' in the panel or 'teacher'); the next user message event is marked with it.
        self.turn_origin = 'user'
        self.next_origin = None
        self.starting_turn = False
        self.input_lock = asyncio.Lock()
        self.queued = collections.deque()
        self.inputs = {}
        self.next_inputs = []
        self.drain_task = None
        # Seq of the event log when the teacher last sent a message (ars_student_wait reads the turn after it).
        self.sent_seq = 0
        self.reply_seq = 0  # seq of the student's last message ars_student_wait has given to the teacher
        # Images this session received (ARS tools, panel attachments), oldest first: id -> dict(source, mime, data, step,
        # width, height, bytes, t), for the teacher's ars_student_read; outside the event log.
        self.images = collections.OrderedDict()
        self.image_ids = itertools.count(1)
        self.image_bytes = 0
        self.images_evicted = 0
        # Where the tier 3 policy came from: 'start' (the start request), 'env' (ARS_AGENT_TERMINAL_POLICY), 'teacher'
        # (ars_student_policy_write) or None (none yet); `policy_record` is the run file it was recorded in. Every policy
        # gets the next version; a teacher's write waits in `policy_pending` until the session's next turn starts.
        self.policy_source = None
        self.policy_record = None
        self.policy_version = 0
        self.policy_count = 0
        self.policy_pending = None
        self.policy_history = []
        # The last messages this session was sent (origin, text), carried into a fresh thread; threads it has had.
        self.inbox = collections.deque(maxlen=CARRY_MESSAGES)
        self.threads = 1
        self.resumed_from = None
        self.budget = Budget()
        self.budget_ended = False
        self.budget_started = time.monotonic()
        self.budget_watch = None
        self.token_usage = 0
        self.articulation = {}
        self.task_text = ''
        # A student's task as the driver gives it, and the thread (number) whose first turn had it: see task_due.
        self.task, self.task_thread = '', 0
        # A delegated worker (service.start `worker`): {id, parent, item}; else None. A session started with `delegation`
        # (session/delegate.py config: prompt, budget_tokens, max_workers, timeout_s, model) may delegate items.
        self.worker = None
        self.delegation = None

    @property
    def active(self):
        return self.backend is not None and self.state not in {'closed', 'failed'}

    def task_due(self, texts):
        """The driver's task for the first turn of a thread, whoever starts it, when it is not one of `texts`; else ''."""
        if not self.task or self.task_thread == self.threads:
            return ''
        self.task_thread = self.threads
        return '' if self.task in texts else 'Task: ' + self.task

    def chosen_images(self, count=None, span=None, ids=None):
        """The images of this session one ars_student_read call selects, as (id, item); without a selection none."""
        from ..tools.core import ToolError
        newest = list(reversed(self.images.items()))
        if sum(x is not None for x in (count, span, ids)) > 1:
            raise ToolError('select images with one of image_count, image_range or image_ids')
        if count is not None:
            return newest[:int(count)]
        if span is not None:
            first, last = (int(v) for v in span)
            if first > last:
                raise ToolError('image_range is [first, last] with first <= last (0 = newest)')
            return newest[first:last + 1]
        missing = [i for i in ids or () if i not in self.images]
        if missing:
            raise ToolError(f'no student images {missing}; ids: {[key for key, _ in newest]}')
        return [(i, self.images[i]) for i in ids or ()]
