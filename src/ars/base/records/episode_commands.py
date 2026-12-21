"""Export a portable episode slice of the worker's operation journal."""
import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ars.base.contracts.robots.control import DEFAULT_SPEED_FRACTION
from ars.base.records.artifacts import atomic_json


def export_episode(worker, destination, count, revision, agent_budgets, *, start=None):
    config = json.loads((worker / 'config.json').read_bytes())
    if revision is None:
        definition = destination.with_name(destination.stem.removesuffix('-commands') + '-revision.json')
        atomic_json(definition, config['effective'])
    else:
        definition = Path(revision['definition'])
    settings = config.get('replay')
    if settings is None:
        manifest = json.loads((worker / 'manifest.json').read_bytes())
        diagnostics = manifest['diagnostics']
        settings = dict(candidate_commit=manifest['candidate_commit'], package_sha256=None,
                        device=diagnostics['device'], use_cuda_graph=diagnostics['captured'],
                        checkpoints=diagnostics['checkpoints']['enabled'], allow_ik_objectives=False)
    mode = config['effective'].get('solver_options', {}).get('deterministic', 'off')
    metadata = dict(settings, default_speed_fraction=DEFAULT_SPEED_FRACTION, deterministic=mode,
                    definition=definition.name, config_sha256=config['sha256'],
                    agent_budgets=agent_budgets, start=start)
    db = sqlite3.connect((worker / 'operations.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    try:
        rows = db.execute('SELECT request_id,sequence,digest FROM requests WHERE sequence < ? ORDER BY sequence', (count,))

        def read(entry):
            request, sequence, digest = entry
            name = 'command-' + hashlib.sha256(request.encode()).hexdigest() + '.json'
            data = (worker / name).read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f'INCOMPLETE_JOURNAL: receipt {sequence}')
            receipt = json.loads(data)
            row = {k: receipt[k] for k in ('sequence', 'command', 'status', 'before', 'after')}
            detail = receipt.get('data')
            row['reason'] = detail.get('reason') if isinstance(detail, dict) else None
            return row

        # A reused worker holds thousands of receipts; reading them one by one took minutes after each trial.
        with ThreadPoolExecutor(16) as pool:
            commands = list(pool.map(read, rows.fetchall()))
        if len(commands) != count:
            raise ValueError('INCOMPLETE_JOURNAL: missing worker receipts')
        intervals = []
        for start, finish in db.execute('SELECT start,finish FROM intervals ORDER BY id'):
            start = json.loads(start)
            if start['sequence'] > count:
                break
            if finish is None:
                raise ValueError('INCOMPLETE_JOURNAL: unfinished playback interval')
            end = json.loads(finish)
            if end['status'] != 'COMPLETE':
                raise ValueError('INCOMPLETE_JOURNAL: failed playback interval')
            intervals.append(dict(generation=start['generation'], first=start['step'], last=end['step']))
        atomic_json(destination, dict(schema='ars.episode-commands.v1', **metadata, commands=commands,
                                      intervals=intervals), compact=True)
        return metadata
    finally:
        db.close()
