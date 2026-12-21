"""ars_contact_forces: the last solved rigid contacts, and per-finger hand contacts for a named robot or object."""
import json

from ..session.common import ToolError, obj

CONTACT_FIELDS = {'schema': 'meta', 'generation': 'meta', 'step': 'meta', 'time_s': 'meta', 'supported': 'meta',
                  'sample_valid': 'meta', 'backend': 'debug', 'sample': 'debug', 'reason': 'debug', 'contacts': 'world',
                  'hand_contacts': 'world', 'contact_count': 'world', 'returned_count': 'meta', 'truncated': 'meta',
                  'complete': 'meta', 'units': 'meta', 'sign_convention': 'meta'}

# core.ToolSpec fields: write, description, schema, session_allowable, auto_approve, cls, fields, gated, policy.
CONTACT_TOOLS = {
    'ars_contact_forces': (
        False, 'Global rigid contacts; filter_object selects rigid rows by instance. robot/object select extra per-finger hand_contacts.',
        obj({'max_contacts': {'type': 'integer', 'minimum': 1, 'maximum': 4096, 'default': 256},
             'filter_object': {'type': 'string'}, 'robot': {'type': 'string'}, 'object': {'type': 'string'}}),
        True, None, 'scene-read', CONTACT_FIELDS, None, False),
}


class ContactTools:
    async def ars_contact_forces(self, max_contacts=256, robot=None, object=None, filter_object=None):
        from .core import RESULT_LIMIT, command
        state = await self.bridge.state()
        payload = {'max_contacts': 4096 if filter_object else max_contacts}
        if robot is not None:payload['robot'] = robot
        if object is not None:payload['object'] = object
        result = await self.bridge.read('command', command(state['generation'], 'contact_forces', payload))
        if result.get('status') != 'APPLIED':
            raise ToolError('contact_forces: ' + str(result.get('error') or result.get('status')))
        data = dict(result['data'])
        if filter_object and data['sample_valid']:
            rows = [row for row in data['contacts'] if any(
                shape['body'].split('/', 1)[0] == filter_object for shape in row['shapes'])]
            complete = data['complete']
            data.update(contacts=rows[:max_contacts], contact_count=len(rows) if complete else None,
                        returned_count=min(len(rows), max_contacts), complete=complete and len(rows) <= max_contacts,
                        truncated=not complete or len(rows) > max_contacts)
        def size(value):
            return len(json.dumps(value, ensure_ascii=False, separators=(',', ':'), allow_nan=False, default=str))
        if size(data) <= RESULT_LIMIT:
            return data
        contacts = data['contacts']
        data.update(contacts=[], returned_count=0, truncated=bool(contacts) or data['truncated'], complete=False)
        if size(data) > RESULT_LIMIT:
            raise ToolError('contact_forces metadata exceeds the tool output budget')
        low, high = 0, len(contacts)
        while low < high:
            count = (low + high + 1) // 2
            data.update(contacts=contacts[:count], returned_count=count)
            if size(data) <= RESULT_LIMIT:low = count
            else:high = count - 1
        data.update(contacts=contacts[:low], returned_count=low)
        return data
