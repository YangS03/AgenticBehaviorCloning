"""Read the privileged plan selected with the editor scene."""
import base64
from contextlib import nullcontext
import io
import os
from pathlib import Path

from PIL import Image

from ars.base.project.store import PackReader, ProjectStore
from ars.base.project.sealed_scene import read_scene_plan_id
from ars.base.project.plan import read_plan, read_plan_object
from ..session.common import ToolError, obj
from ..session.session_log import CALL_RECORD, interventions

PLAN_SCHEMA = obj({
    'step': {'type': 'string', 'description': 'step id; default all steps'},
    'image_count': {'type': 'integer', 'minimum': 1},
    'image_range': {'type': 'array', 'items': {'type': 'integer', 'minimum': 0}, 'minItems': 2, 'maxItems': 2},
    'image_ids': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1},
    'text_only': {'type': 'boolean'},
})
PLAN_FIELDS = {key: 'plan' for key in ('plan_id', 'schema', 'task', 'video', 'steps', 'review',
                                      'images', 'image_count', 'returned', 'token_cost', '$image')}


class PlanTools:
    def _review_recorder(self):
        record = CALL_RECORD.get()
        if record is None:
            raise ToolError('intervention review requires a recorded agent session')
        return record['recorder']

    def _review_run(self, recorder, run_dir):
        if run_dir is None:
            return recorder.agent.parent
        path = Path(run_dir)
        if not path.is_absolute():
            raise ToolError('run_dir must be an absolute episode run directory')
        path = path.resolve()
        configured = os.environ.get('ARS_AGENT_REVIEW_ROOT')
        runs = Path(configured) if configured is not None else self.bridge.startup.context.path.parents[1]
        if not runs.is_absolute():
            raise ToolError('ARS_AGENT_REVIEW_ROOT must be an absolute directory')
        runs = runs.resolve()
        if not path.is_relative_to(runs):
            raise ToolError(f'run_dir must resolve inside the allowed review root: {runs}')
        if not path.is_dir() or not (path / 'agent').is_dir():
            raise ToolError('run_dir must be a directory containing agent/')
        return path

    async def ars_interventions(self, episode=None, run_dir=None):
        recorder = self._review_recorder()
        return {'interventions': interventions(self._review_run(recorder, run_dir), episode)}

    async def ars_flag_intervention(self, intervention_id, reason, severity='warning', run_dir=None):
        recorder = self._review_recorder()
        if severity not in {'info', 'warning', 'leak'}:
            raise ToolError('severity must be info, warning or leak')
        found = next((item for item in interventions(self._review_run(recorder, run_dir))
                      if item['intervention_id'] == intervention_id), None)
        if found is None:
            raise ToolError(f'unknown intervention {intervention_id}')
        flag = recorder.leak_flag(found, reason, severity)
        if flag is None:
            raise ToolError('leak flag could not be persisted')
        return {'schema': 'ars.leak-flag.v1', 'flag': flag}

    def selected_plan(self):
        source = os.environ.get('ARS_AGENT_PLAN_STORE') or getattr(self.bridge.startup, 'config', None)
        if source is None:return None
        source = Path(source)
        identity = os.environ.get('ARS_AGENT_PLAN_ID')
        if identity is None:
            if source.suffix != '.arsscene':return None
            identity = read_scene_plan_id(source)
        if identity is None:return None
        context = nullcontext(ProjectStore.open(source)) if source.is_dir() else PackReader(source)
        with context as store:return read_plan(store, identity)

    def plan_texts(self):
        def strings(value):
            if isinstance(value, str):yield value
            elif isinstance(value, dict):
                for item in value.values():yield from strings(item)
            elif isinstance(value, list):
                for item in value:yield from strings(item)
        return list(strings(self.selected_plan()))

    async def ars_plan_read(self, step=None, image_count=None, image_range=None, image_ids=None, text_only=False):
        from .core import McpContent, compact
        source = Path(os.environ.get('ARS_AGENT_PLAN_STORE') or self.bridge.startup.config)
        identity = os.environ.get('ARS_AGENT_PLAN_ID')
        if identity is None:
            if source.suffix != '.arsscene':
                raise ToolError('the editor scene has no sealed plan; set ARS_AGENT_PLAN_STORE and ARS_AGENT_PLAN_ID')
            identity = read_scene_plan_id(source)
        if identity is None:
            raise ToolError('the editor scene has no sealed plan')
        context = nullcontext(ProjectStore.open(source)) if source.is_dir() else PackReader(source)
        with context as store:
            plan = read_plan(store, identity)
            steps = [item for item in plan['steps'] if step is None or item['id'] == step]
            if not steps:
                raise ToolError(f'no plan step {step}', 'plan')
            listed = []
            for item in steps:
                for kind in ('keyframes', 'sim_shots'):
                    for ref in item[kind]:
                        listed.append(dict(index=len(listed), id=ref['sha256'], step=item['id'], source=kind, **ref))
            if sum(x is not None for x in (image_count, image_range, image_ids)) > 1:
                raise ToolError('select images with one of image_count, image_range or image_ids')
            if image_count is not None:
                chosen = listed[:image_count]
            elif image_range is not None:
                first, last = image_range
                if first > last:
                    raise ToolError('image_range is [first, last] with first <= last (0 = first plan image)')
                chosen = listed[first:last + 1]
            elif image_ids is not None:
                known = {item['id']: item for item in listed}
                missing = [key for key in image_ids if key not in known]
                if missing:
                    raise ToolError(f'no plan images {missing}', 'plan')
                chosen = [known[key] for key in image_ids]
            else:
                chosen = []
            if text_only:
                chosen = []
            out = dict(plan, plan_id=identity, steps=steps, images=listed, image_count=len(listed),
                       returned=[item['id'] for item in chosen],
                       token_cost='Each returned image costs input tokens: about 1,200 at a 1024 px long side, 200 at 256 px.')
            blocks = []
            for item in chosen:
                data = read_plan_object(store, item['id'])
                with Image.open(io.BytesIO(data)) as picture:
                    mime = Image.MIME[picture.format]
                blocks.append(dict(type='image', data=base64.b64encode(data).decode('ascii'), mimeType=mime))
        if not blocks:
            return out
        return McpContent(blocks + [dict(type='text', text=compact(out))])
