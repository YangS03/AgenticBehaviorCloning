"""Serializable control-intent transactions; no physics or transport dependencies."""
from copy import deepcopy
import uuid


class ControlHistory:
    def __init__(self, *, session=None, capacity=300):
        self.session = session or uuid.uuid4().hex
        self.capacity = capacity
        self.version = 0
        self.segment = uuid.uuid4().hex
        self.records = []
        self.path = []
        self.cursor = 0
        self.active = None
        self.used_ids = set()

    def begin(self, transaction_id, generation, target, action):
        if self.active or transaction_id in self.used_ids:
            raise ValueError('transaction active or transaction_id already used')
        self.used_ids.add(transaction_id)
        self.active = dict(id=transaction_id, session=self.session, segment=self.segment,
            generation=generation, target=deepcopy(target), action=action, before=None, after=None,
            input_seq=-1, requests=[], status='ACTIVE', step=None, fields=[], start_version=self.version+1,
            constraint_identity=self.segment if target['kind'] in {'rigid','region'} else None, parent=self.path[self.cursor-1] if self.cursor else None)
        self.version += 1

    def require(self, transaction_id, sequence=None):
        if not self.active or self.active['id'] != transaction_id:
            raise ValueError('transaction is not active')
        if sequence is not None and sequence <= self.active['input_seq']:
            raise ValueError('stale input sequence')
        return self.active

    def update(self, transaction_id, sequence, request_id, capture, apply, step):
        record = self.require(transaction_id, sequence)
        # Capture immediately before the first write, never from a view or physical pose.
        if record['before'] is None:
            record['before'] = deepcopy(capture())
        record['input_seq'] = sequence
        record['requests'].append(request_id)
        try:
            return apply()
        finally:
            # A failing adapter may have accepted part of a write; retain observable controls.
            record['after'] = deepcopy(capture())
            record['step'] = step
            self.version += 1

    def end(self, transaction_id, status='COMPLETED'):
        # Delayed cleanup is idempotent only inside the retained current segment.
        for ended in self.records:
            if ended['id'] == transaction_id and ended['segment'] == self.segment:
                return deepcopy(ended)
        record = self.require(transaction_id)
        record['status'] = status
        record['finish_version'] = self.version + 1
        if record['before'] is not None and record['after'] is not None:
            record['fields'] = [key for key in record['before'] if record['before'][key] != record['after'][key]]
            if isinstance(record['before'].get('values'), dict):
                record['fields'] = [key for key in record['fields'] if key != 'values'] + [
                    'values.'+key for key in record['before']['values']
                    if record['before']['values'][key] != record['after']['values'][key]]
        record['changed'] = record['before'] is not None and record['before'] != record['after']
        if record['changed']:
            self.path = self.path[:self.cursor]
            self.path.append(record['id'])
            self.cursor = len(self.path)
        self.records.append(record)
        self.active = None
        while len(self.records) > self.capacity:
            expired = self.records.pop(0)['id']
            if expired in self.path:
                index = self.path.index(expired)
                if index < self.cursor:
                    self.path = self.path[index+1:]
                    self.cursor -= index+1
                else:
                    # A missing predecessor cannot be skipped during redo.
                    self.path = self.path[:index]
        self.version += 1
        return deepcopy(record)

    def interrupt(self):
        if self.active: self.end(self.active['id'], 'INTERRUPTED')

    def boundary(self, reason):
        self.interrupt()
        self.path = []
        self.cursor = 0
        self.segment = uuid.uuid4().hex
        self.version += 1
        self.boundary_reason = reason

    def travel(self, direction, expected_version, restore):
        if self.active: raise ValueError('finish active transaction before history traversal')
        if expected_version != self.version: raise ValueError('stale history version')
        index = self.cursor - 1 if direction == 'undo' else self.cursor
        if index < 0 or index >= len(self.path): raise ValueError('history boundary reached')
        record = next(r for r in self.records if r['id'] == self.path[index])
        # Restore must validate and roll back on failure. Only success moves the cursor.
        restore(deepcopy(record), deepcopy(record['before' if direction == 'undo' else 'after']))
        self.cursor += -1 if direction == 'undo' else 1
        self.version += 1
        return self.snapshot()

    def snapshot(self):
        return deepcopy(dict(schema='ars.control-history.v1', session=self.session,
            segment=self.segment, version=self.version, records=self.records, active=self.active,
            path=self.path, cursor=self.cursor, can_undo=self.cursor > 0 and self.active is None,
            can_redo=self.cursor < len(self.path) and self.active is None, capacity=self.capacity))
