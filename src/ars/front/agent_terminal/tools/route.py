"""Build-only, single-use profile selection for an ambiguous pipeline input."""
import json
import os
from pathlib import Path

from ..session.common import ToolError, obj

ROUTE_SCHEMA = obj({'profile': {'type': 'string', 'enum': []},
                    'reason': {'type': 'string', 'maxLength': 300}}, ('profile', 'reason'))
ROUTE_FIELDS = {key: 'meta' for key in ('profile', 'reason', 'prompt', 'stages', 'end_artifact', 'pre_trial')}


def route_config():
    path = os.environ.get('ARS_AGENT_ROUTE_CONFIG')
    return json.loads(Path(path).read_text(encoding='utf-8')) if path else None


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n', encoding='utf-8')
    temporary.replace(path)


class RouteTools:
    async def ars_route_select(self, profile, reason):
        config = route_config()
        if config is None:raise ToolError('profile selection is not available')
        if not isinstance(profile, str) or profile not in config['choices']:
            raise ToolError('profile must be one of '+', '.join(config['choices']))
        if not isinstance(reason, str) or len(reason) > 300:raise ToolError('reason must be at most 300 characters')
        route = Path(config['route_path'])
        if route.exists():raise ToolError('profile selection may be called once')
        choice = config['choices'][profile]
        workspace = Path(config['workspace_path'])
        data = json.loads(workspace.read_text(encoding='utf-8'))
        data['profile'] = choice['pin']
        write_json(workspace, data)
        write_json(route, dict(profile=profile, route_source='agent', route_reason=reason))
        return dict(profile=profile, reason=reason, **choice['result'])
