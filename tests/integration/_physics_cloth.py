"""Compare measured cloth behaviour with the frozen acceptance table."""
import json
import os
from pathlib import Path
import sys

from ars.base.records.artifacts import RunContext
import importlib.util

FIXTURE = Path(__file__).resolve().parents[1]/'fixtures'/'physics_cloth'
_spec = importlib.util.spec_from_file_location('cloth_measure',FIXTURE/'measure.py')
measure = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(measure)


TABLE = FIXTURE/'acceptance.json'


def failures(scenario, values):
    rows = json.loads(TABLE.read_text(encoding='utf-8'))['metrics']
    return [f"{scenario}.{r['metric']}={values[r['metric']]} {r['unit']} ({r['kind']} {r['threshold']})"
            for r in rows if r['scenario']==scenario
            and ((values[r['metric']]>r['threshold']) if r['kind']=='max' else (values[r['metric']]<r['threshold']))]


def run(scenario, *, weak=None):
    context = RunContext.create(task_id='physics-cloth-'+scenario+('-weak' if weak else ''),candidate_commit='0'*40)
    values = getattr(measure,scenario)(os.environ.get('ARS_TEST_DEVICE','cpu'),context.temporary,context.cache,**({'weak':weak} if weak else {}))
    print('ARS_CLOTH_ACCEPTANCE '+json.dumps(dict(scenario=scenario,values=values)),file=sys.stderr,flush=True)
    (context.temporary/'measured.json').write_text(json.dumps(values,indent=2),encoding='utf-8')
    return values
