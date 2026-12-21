"""Merge trajectory reset sets built at different board poses into one reset set for board-pose training.

    python merge_board_rows.py <out_dir> <nominal reset_set.json> --pose <reset_set.json> DX_M DY_M YAW_DEG [--pose ...]

Why: `init_state.fixed_body_pose` draws a board pose per episode and moves the board and the parts lying on it, but not
the robot. A reset row in which the robot already holds or touches the part is then wrong for any pose but its own.
So the expert is run at K board poses (`--board`), a reset set is built from each run with the board at that pose
(build_resets.py, SGS_BOARD_POSE), and this script stacks them. The merged states.npz gets `fixed_body_offset`
(rows, 1, 3) = [dx, dy, yaw rad] of each row; the env then resets such a row at its own pose instead of a random one.

Rows of the nominal set get offset 0, except time bin 0 (the arm has not reached the board yet): those keep NaN = a
random pose per episode with the part carried along, so the real start covers the whole range, not K points.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from ars.base.contracts.learning.reset_set import COLUMNS, reset_set_sha256, validate_reset_set
from ars.app.learning.init_state.reset_sets import write_npz


def load(path):
    manifest = json.loads(Path(path).read_text())
    return manifest, np.load(Path(path).parent / 'states.npz')


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('nominal', type=Path)
    ap.add_argument('--pose', nargs=4, action='append', required=True, metavar=('RESET_SET', 'DX_M', 'DY_M', 'YAW_DEG'))
    args = ap.parse_args(argv)
    base, states = load(args.nominal)
    columns = {c: [states[c]] for c, _, _ in COLUMNS}
    index = [dict(family='trajectory', provenance=dict(r['provenance'])) for r in base['index']]
    offsets = [[math.nan] * 3 if r['provenance']['time_bin'] == 0 else [0.] * 3 for r in index]
    poses = []
    for path, dx, dy, yaw in args.pose:
        manifest, data = load(path)
        for key in ('scene_sha256', 'task_sha256', 'layout'):
            if manifest[key] != base[key]:
                raise ValueError(f'{path}: {key} differs from the nominal reset set')
        pose = [float(dx), float(dy), float(yaw)]
        for c in columns:
            columns[c].append(data[c])
        index += [dict(family='trajectory', provenance=dict(r['provenance'], board_pose=pose)) for r in manifest['index']]
        offsets += [[pose[0], pose[1], math.radians(pose[2])]] * len(manifest['index'])
        poses.append(dict(pose=pose, rows=len(manifest['index']), source_reset_set=reset_set_sha256(manifest)))
    order = sorted(range(len(index)), key=lambda i: (index[i]['provenance']['time_bin'], i))
    arrays = {c: np.concatenate(parts)[order] for c, parts in columns.items()}
    arrays['fixed_body_offset'] = np.asarray(offsets, np.float32)[order].reshape(len(order), 1, 3)
    index = [dict(index[i], id=k) for k, i in enumerate(order)]
    args.out.mkdir(parents=True, exist_ok=True)
    digest = write_npz(args.out / 'states.npz', arrays)
    family = base['families']['trajectory']
    params = dict(family['params'], board_pose_rows=dict(
        poses=poses, nominal_reset_set=reset_set_sha256(base),
        recipe='rows of expert runs at each board pose keep that pose (states.npz fixed_body_offset: dx, dy, yaw rad); '
               'nominal rows: bin 0 a random pose per episode (NaN), later bins the nominal pose'))
    manifest = dict(base, families=dict(base['families'], trajectory=dict(family, count=len(index), params=params)),
                    index=index, states=dict(path='states.npz', sha256=digest, count=len(index)))
    manifest = validate_reset_set(manifest)
    (args.out / 'reset_set.json').write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding='utf-8')
    per = {}
    for record in index:
        per[record['provenance']['time_bin']] = per.get(record['provenance']['time_bin'], 0) + 1
    print(json.dumps(dict(path=str(args.out / 'reset_set.json'), sha256=reset_set_sha256(manifest), rows=len(index),
                          poses=len(poses), per_bin=per)))


if __name__ == '__main__':
    main()
