"""Build-mode scene tools: the agent creates, places, moves and removes scene objects as Git revisions of the scene
repository (ars.base.project.scene_repo), gated by an editor scene reload (ars.app.runtime.reload.scene_reload).

Every approved write runs one fixed sequence, never touching the ARS source checkout:

    build + contract check (worker interpreter, in .agent/) -> approval -> lock -> edit -> commit -> reload -> receipt

- The check (``ars assets pack --check`` / ``ars assets check --load``) runs before the approval, so the user is only
  asked for edits that load; it runs as a subprocess of the worker interpreter (the editor server imports no physics).
- The commit carries trailers (``ARS-Tool``, ``ARS-Request``, ``ARS-Parent-Config``) and is authored by "ARS agent".
- A commit that changes only files the worker never reads (``worker_unread``: log.md, evidence/final/,
  evidence/<name>.json sidecars and the evidence/files/ copies) needs no reload: the running revision becomes that commit (status COMMITTED).
- Otherwise the gate is the reload (P1b ``startup.reloader.reload``, carry ``unchanged``). When it does not report RELOADED, the
  commit is backed out with a new ``git revert`` commit (``ARS-Reverts`` / ``ARS-Gate: rejected``; no history rewrite),
  so HEAD's tree is again the tree the running scene was built from, and the error is returned; the old scene stays.
- In a rec workspace the edit is also appended to ``.recon/trajectory.jsonl`` (status ``ok`` or ``rejected``).
- There is no undo tool: reverting is plain Git in the scene repository, followed by a reload.

Input files live in the git-ignored ``.agent/`` work directory of the scene repository, the agent's working directory in
build mode (sandbox workspace-write, writes limited to it). The agent's shell may create and run
files there; ``ars_asset_stage`` writes one file there through the server (text or base64, size- and path-checked) and
works without a shell. Git operations on the scene repository are done only by these tools."""
from ars.base.process.watched import PROGRESS_STALL_S, Stalled, kill_tree, start_watched, watched_run
from ..session.session_log import CALL_RECORD

import asyncio
import base64 as b64
from contextlib import nullcontext, suppress
import binascii
import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import shutil
import time
import uuid

from ars.world.robots.description import MODEL_LIMIT
from ars.app.runtime.reload.scene_gate import SceneGate
from ars.base.contracts.render.gpu_slots import GPU_SLOTS, gpu_slot
from ars.base.contracts.scene.repo import (EVIDENCE_FILES, VIDEO_EVIDENCE_FIELDS, cited_evidence, portable_evidence,
                                      resolve_reference, stored_reference, worker_unread)
from ars.base.contracts.robots.part_roles import PART_ROLES, part_roles_problem

from . import checks_progress, scene_behavior, scene_look, scene_objects, warm_python
from .collision_jobs import FIT_FIELD, CollisionJobs
from .physics_fields import FILM_TOOL_SPEC, PhysicsFieldTools
from .scene_head import conflict, head_conflict, object_targets
from .scene_line import SceneLineTools, on_line
from .scene_preflight import BUILD_DIR, ScenePreflight, apply_mjcf_free, library_row, settle_added, strip_settle_specs
from .scene_look import render_only
from .source_cameras import CAMERA_FIT_TAGS, CAMERA_FIT_TOOL, CAMERAS_EXAMPLE, SourceCameraTools, camera_estimates
from .section_view import RECORDING_RENDER_PROPS, SECTION_TAGS, render_section_view, validate_section_call
from .source_compare import ESTIMATED, compare_requests, estimated_cameras, frame_pairs, source_comparison, source_video, video_frames
from ..backend.tags import IMAGE
from .scene_drop import drop, move
from ..session.common import CALL_ACCESS, CALL_ARGUMENTS, CALL_RUN, LEASE_TEXT, QUAT, REFUSED, VEC3, ToolError, normalized, obj, rounded

# The control lease after an agent reload follows the editor's switch (editor_server LEASE_REGRANT_ORIGINS, user
# decision: origin 'agent' re-grants the lease the page held, other reloads drop it). The receipt's `lease` says which;
# on 'regrant' the tool waits up to LEASE_WAIT_S for the page to hold the lease again on the new worker.
LEASE_WAIT_S = 10.
STAGE_FILE_LIMIT = 512 * 1024          # decoded bytes per ars_asset_stage call (the MCP request limit is 1 MiB)
AGENT_TOTAL_LIMIT = 1024 ** 3   # whole .agent/ work directory
STAGE_SUFFIXES = {'.obj', '.stl', '.mtl', '.png', '.jpg', '.jpeg', '.xml', '.json', '.glb', '.gltf', '.bin', '.ply', '.off', '.txt', '.md', '.py'}
PART = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}\Z')
# A large CoACD build took 819 seconds for a vase.
CHECKS_OUTPUT = 12000  # characters of the checks output tail ars_checks returns
USAGE_EXIT = 2  # the checks CLI's exit code for a command line or workspace error (argparse, ReconError)
LOCK_TIMEOUT = 5.
# GPU subprocesses (renders, view checks) share the process's slots with the seal stage's final video
COLLECTION = 'objects'

RECORD_FILE_LIMIT = 128 * 1024 ** 2   # bytes per file ars_scene_write_records commits
RECORD_SUFFIXES = {'.json', '.png', '.jpg', '.jpeg', '.mp4', '.npz'}
DRIVER_LINE = '> driver:'      # log.md lines the pipeline driver writes; the agent's log.md must keep them
# The verified ref section on sidecars and evidence records, as ars_docs_read names it (agent_workflows_verified/refs).
EVIDENCE_DOC = 'refs/scene.md#object-sidecars (ars_docs_read)'
RECEIPT_CHARS = 300   # an evidence receipt longer than this lists one hash for the whole write instead of one per kind
TASK_EVIDENCE = ('plan', 'trials', 'rule_reasons', 'robots', 'hint_review')  # <run_dir>/inputs/task.json, not a sidecar


def evidence_refusal(problem, example):
    """A write_evidence refusal: the problem, what the tool accepts, one valid call and the doc anchor."""
    return (f'{problem}. scope object: fields of evidence/<entity>.json (params, parts, limitations, support, ...); scope '
            f'scene with object video: {"|".join(VIDEO_EVIDENCE_FIELDS)}; task evidence ({", ".join(TASK_EVIDENCE)}) is '
            f'<run_dir>/inputs/task.json, not a sidecar. Example: {example}. See {EVIDENCE_DOC}')


EVIDENCE_EXAMPLE = '{"object":"video","scope":"scene","kind":"contacts","payload":[{"id":"c1","object":"cup","frames":[30,80]}]}'


def records_refusal(problem):
    return (f'{problem}. files maps log.md (from a .md file) or evidence/final/<name> ({"/".join(sorted(RECORD_SUFFIXES))}) '
            'to a source file relative to .agent/ or absolute. Example: {"files":{"evidence/final/final.mp4":'
            f'"renders/final.mp4"}}}}. See {EVIDENCE_DOC}')


def same_physics(repo, base):
    """Whether HEAD has the physics of revision `base` (the running worker's): records-only or render-only changes."""
    changed = repo.git('diff', '--name-only', '--no-renames', base, 'HEAD', '--').splitlines()
    return all(map(worker_unread, changed)) or render_only(repo, base, 'HEAD', changed)


PARAM_ATTRS = ('pos', 'quat', 'euler', 'size', 'fromto', 'axis', 'range', 'mass', 'density', 'friction',
               'damping', 'frictionloss', 'armature', 'rgba', 'stiffness', 'springref')

ASSET_NAME = {'type': 'string', 'pattern': '^[A-Za-z][A-Za-z0-9_]*$', 'maxLength': 40}
SPEC = {'type': 'object', 'properties': {'kind': {'enum': ['primitives', 'mesh', 'mjcf', 'import', 'library']}},
        'description': 'Fixed primitive example: {"kind":"primitives","free":false,"geoms":[{"type":"sphere","size":[0.1]}]}',
        'required': ['kind'], 'additionalProperties': True}

# name -> (kind, description, schema). kind: 'read' (no approval), 'stage' (writes only .agent/, no approval),
# 'write' (one approval, a scene revision). Descriptions: what the tool does and its key limits; the usage is in
# docs/specs/agent-tools.md (linked from the tool's capability-tree node, tools.TOOL_NODES).
INSPECT_COST = 'Uses the GPU.'
INSPECT_SCHEMA = obj({'out': {'type': 'string', 'description': 'new .agent/ directory'},
                      'samples': {'type': 'string', 'description': 'absolute; default start state'},
                      'cameras': {'type': 'array', 'items': {'type': 'string'}},
                      'views': {'type': 'array', 'items': obj({'id': {'type': 'string'}, 'eye': VEC3, 'target': VEC3,
                                                                'fov_deg': {'type': 'number'}, 'width': {'type': 'integer'},
                                                                'height': {'type': 'integer'}}, ('id', 'eye', 'target'))},
                      'at': {'type': 'array', 'items': {'type': 'integer'}}, 'every': {'type': 'integer', 'minimum': 1},
                      'goals': {'type': 'array', 'items': obj({'name': {'type': 'string'}, 'goal': {'type': 'object'}}, ('name', 'goal'))},
                      'objects': {'type': 'array', 'items': {'type': 'string'}}, 'height': {'type': 'integer'}}, ('out',))
# ars_view_change alone reads the change tolerances (ars.app.runtime.media.inspect).
CHANGE_SCHEMA = dict(INSPECT_SCHEMA, properties={**INSPECT_SCHEMA['properties'], 'tolerances': obj(
    {'colour': {'type': 'number'}, 'depth_m': {'type': 'number'}})})
SCENE_TOOLS = {
    'ars_cloth_state': ('read', 'Cloth centroid, bbox, coverage, stretch, height, contact loads and particle Goal leaf values '
                       '(m, N). cloth_faces_penetrating_rigid_hulls counts distinct cloth faces partly or wholly inside a rigid collision hull.',
                       obj({'name':{'type':'string'}, 'sets':{'type':'array','items':{'type':'string'}},
                            'leaves':{'type':'array','items':{'type':'object'}}}, ('name',))),
    'ars_scene_set_robots': ('write', 'Replace the scene robots with v2 pack instances, validated and compiled first.',
                            obj({'robots': {'type': 'array', 'items': {'type': 'object'}}, 'draw': {'type': 'object'}})),
    'ars_scene_set_cameras': ('write', 'Replace the designated cameras (robot mounts or free; model pinhole, or fisheye with lens {k: [k1..k4], fov_deg}, colour only); an empty list clears them.',
                             obj({'cameras': {'type': 'array', 'items': {'type': 'object'}}}, ('cameras',))),
    'ars_scene_set_lighting': ('write', 'Set the scene lighting (render-only), the only lighting you write. The ray-traced '
                               'renderers draw it; newton_warp ignores it. Optional ars.render-appearance.v2 fields: '
                               'environment {hdr, multiplier, rotation_deg}, key_light, lights (spot, point, '
                               'directional or area; real light sources only; spot inner_deg/outer_deg are half angles), '
                               'view {tone_mapper, exposure_ev}. hdr: scene-relative or '
                               '${ARS_CATALOGUE_ROOT}/content/environments/<file> (index.json there). null restores the default stage.',
                               obj({'lighting': {'type': ['object', 'null']}}, ('lighting',))),
    'ars_scene_set_look': scene_look.TOOL_SPEC,
    'ars_scene_set_films': FILM_TOOL_SPEC, 'ars_scene_set_contamination': ('write', 'Declare stained surfaces, cleaning bodies (rigid, soft, or cloth_uipc cloths), and optional liquids [{particle, mode: deposit|rinse}]; shape masks take projection surface|flat, side +|-, and surface anchor [u,v] for a one-sided decal measured along the surface.',
                                    obj({'surfaces':{'type':'array','items':{'type':'object'}}}, ('surfaces',))),
    'ars_scene_set_liquids': ('write', 'Replace particles: liquids {name, material (water|milk|shampoo|honey or grains; calibrated heaps: rice_repose|sugar_repose|sand_repose|cereal_repose), fill {container|region|emitter, volume_ml}} (emitter fields in capability 3.3.4); '
                              'filled_shell (beanbag) fill {size, position, shell, contents, shape, fill_fraction, mass} with two_way coupling. Optional max_age_s (evaporation) and particle_options.sinks (drain/absorb bodies or cloth_uipc towels with capacity_ml). containers: measured bodies; surface_fluids: 2D layers.',
                              obj({'thermal': {'type': ['object', 'null']}, 'gas': {'type': ['object', 'null']}, 'particle_options': {'type': 'object'}, 'liquids': {'type': 'array', 'items': {'type': 'object'}},
                                   'containers': {'type': 'array', 'items': {'type': 'string'}}, 'surface_fluids': {'type': 'array', 'items': {'type': 'object'}}}, ('liquids',))),
    'ars_scene_set_rules': ('write', 'Replace each supplied field. Use [] to clear constraints or rules and null to clear behavior.',
                           obj({'passive_forces': {'type': 'object'}, 'constraints': {'type': 'array', 'items': {'type': 'object'}},
                                'rules': {'type': 'array', 'items': {'type': 'object'}},
                                'behavior': {'type': ['string', 'null']}})),
    'ars_scene_set_ground': ('write', 'Set the ground plane height (world Z, m); turning it off needs a reason.',
                            obj({'height': {'type': 'number'}, 'implicit': {'type': 'boolean'},
                                 'reason': {'type': 'string'}}, ('height',))),
    'ars_scene_set_deformables': ('write', 'Replace softs and cloths; a soft {kind: cushion|pillow|bolster, name, position, fill?: cotton|cotton_lumbar|memory_foam|latex, size?}. '
                                  'Cloth: libuipc (kind=bag/paper, cloth_uipc.cargo) or backend="fba" with softs/contact_stiffness.',
                                  obj({'softs': {'type': 'array', 'items': {'type': 'object'}}, 'fba': {'type': 'object'},
                                       'porous_bath': {'type':'object'}, 'cloths': {'type':'array', 'items':{'type':'object'}}, 'backend': {'type': 'string'}, 'cloth_uipc': {'type': 'object'},
                                       'contact_stiffness': {'type':'number'}, 'self_contact': {'type':'boolean'},
                                       'soft_iterations': {'type': 'integer'}, 'substeps': {'type': 'integer'},
                                       'solver_iterations': {'type': 'integer'}, 'control_hz': {'type': 'number'}}, ('softs',))),
    'ars_scene_write_evidence': ('write', 'Replace each supplied evidence field (mode=update merges parameter keys): scope object, evidence/<entity>.json; scope scene, object video, evidence/video.json (' + '|'.join(VIDEO_EVIDENCE_FIELDS) + '); outside files are copied in.',
                                obj({'object': {'type': 'string'}, 'kind': {'type': 'string'}, 'payload': {},
                                     'mode': {'enum': ['replace', 'update']},
                                     'scope': {'type': 'string', 'enum': ['object', 'scene']},
                                     'entries': {'type': 'array', 'minItems': 1, 'items': obj({'kind': {'type': 'string'}, 'payload': {}}, ('kind', 'payload'))}},
                                    ('object',))),
    'ars_scene_write_records': ('write', 'Commit records (log.md, evidence/final/<name> up to '
                                f'{RECORD_FILE_LIMIT // 1024 ** 2} MiB) from sources relative to .agent/ or absolute; append adds text to log.md.',
                                obj({'files': {'type': 'object', 'additionalProperties': {'type': 'string'}}, 'append': {'type': 'string'}})),
    'ars_scene_revisions': ('read', 'Scene repository timeline, newest first, with each commit\'s tool and gate and the running '
                            'revision.',
                            obj({'limit': {'type': 'integer', 'minimum': 1, 'maximum': 200, 'default': 20}})),
    'ars_scene_diff': ('read', 'Diff of two scene revisions: objects added, removed, moved or changed, MJCF parameters, '
                       'files.',
                       obj({'base': {'type': 'string', 'default': 'HEAD~1'}, 'head': {'type': 'string', 'default': 'HEAD'}})),
    'ars_scene_object_model': ('read', 'One scene object\'s scene.json item, pack manifest and entry MJCF (at most '
                               f'{MODEL_LIMIT // 1024} KiB).',
                               obj({'name': {'type': 'string'}}, ('name',))),
    'ars_asset_stage': ('stage', f'Write one input file (at most {STAGE_FILE_LIMIT // 1024} KiB per call) into .agent/; the '
                        'scene is unchanged.',
                        obj({'path': {'type': 'string'}, 'text': {'type': 'string'}, 'base64': {'type': 'string'},
                             'append': {'type': 'boolean'}}, ('path',))),
    'ars_recording_render': ('stage', 'GPU render of committed start, episode (bg), or section to .agent/.',
                             obj(RECORDING_RENDER_PROPS, ('out',))),
    'ars_view_visibility': ('stage', 'Visible fraction and occluders per object and view, on a recorded trial or the start '
                            'state. ' + INSPECT_COST, INSPECT_SCHEMA),
    'ars_view_coverage': ('stage', 'Image fraction covered by modelled geometry per view and sample, with a coverage image. ' + INSPECT_COST, INSPECT_SCHEMA),
    'ars_view_change': ('stage', 'Visible change of each Goal\'s moved objects per view over its sub-goal interval of a '
                        'trial. ' + INSPECT_COST, CHANGE_SCHEMA),
    'ars_asset_check': ('read', 'Build an object from `spec` in .agent/; check it against the asset contract, optionally '
                        'drop-probed. Pass objects for parallel indexed checks.',
                        obj({'name': ASSET_NAME, 'spec': SPEC, 'objects': {'type': 'array', 'minItems': 1,
                             'items': obj({'name': ASSET_NAME, 'spec': SPEC}, ('name', 'spec'))},
                             'drop_probe': obj({'radius': {'type': 'number', 'exclusiveMinimum': 0},
                                                'points': {'type': 'array', 'minItems': 1, 'items': {
                                                    'type': 'array', 'minItems': 4, 'maxItems': 4,
                                                    'items': {'type': 'number'}}}}, ('radius', 'points'))})),
    'ars_scene_add_object': ('write', 'Check and add one or many objects.',
                             obj({'name': ASSET_NAME, 'spec': SPEC, 'position': VEC3, 'quaternion': QUAT, 'replace': {'type': 'boolean'},
                                  'objects': {'type': 'array', 'minItems': 1, 'items': {'type': 'object',
                                              'properties': {'name': ASSET_NAME}, 'required': ['name', 'spec', 'position']}}})),
    'ars_scene_drop': ('write', 'Release the named objects and keep their stable placement. An optional release height sets their starting Z in metres.',
                       obj({'names': {'type': 'array', 'minItems': 1, 'uniqueItems': True, 'items': {'type': 'string'}},
                            'release_height': {'type': 'number'}}, ('names',))),
    'ars_scene_move_object': ('write', 'Set one object\'s placement; it restarts at rest.', obj({'name': {'type': 'string'}, 'position': VEC3, 'quaternion': QUAT}, ('name',))),
    'ars_scene_remove_object': ('write', 'Remove name or names and their unshared files.',
                                obj({'name': {'type': 'string'}, 'names': {'type': 'array', 'minItems': 1, 'items': {'type': 'string'}}})),
    'ars_scene_set_params': ('write', 'Change MJCF attributes or initial joints of one object\'s named elements, or its restitution; checked first.',
                             obj({'name': {'type': 'string'}, 'params': {'type': 'object', 'minProperties': 1, 'maxProperties': 64,
                                  'patternProperties': {r'^(restitution|[^.]+\.initial)$': {'type': 'string'}},
                                  'additionalProperties': {'type': 'string', 'maxLength': 200}}}, ('name', 'params'))),
    **CAMERA_FIT_TOOL,
}
# Writes whose reload is deferred by default (_scene_write): they commit now (status DEFERRED) and the running scene reloads
# once for all pending edits before the next tool that reads it (tools.LIVE_SCENE_TOOLS -> SceneTools.flush_scene) or with
# the next write that passes `reload: true` (SCENE_RULES).
DEFERRABLE =('ars_scene_set_robots', 'ars_scene_set_cameras', 'ars_scene_set_lighting', 'ars_scene_set_look', 'ars_scene_set_contamination', 'ars_scene_set_liquids', 'ars_scene_set_films',
              'ars_scene_set_rules', 'ars_scene_set_ground', 'ars_scene_set_deformables', 'ars_scene_add_object',
              'ars_scene_drop', 'ars_scene_move_object', 'ars_scene_remove_object', 'ars_scene_set_params')
for _name in DEFERRABLE:
    SCENE_TOOLS[_name][2]['properties']['reload'] = {'type': 'boolean'}

SCENE_RULES ="""- Build mode: scene edits are Git revisions of the scene repository, made only with ars_scene_add_object /
  ars_scene_move_object / ars_scene_remove_object / ars_scene_set_params / ars_scene_set_robots / ars_scene_set_cameras /
  ars_scene_set_lighting / ars_scene_set_look / ars_scene_set_rules / ars_scene_set_ground / ars_scene_set_deformables /
  ars_scene_set_liquids / ars_scene_set_films / ars_scene_write_evidence / ars_scene_write_records; each runs without approval and commits to the scene repository. The other edits do
  not reload the running scene (status DEFERRED); the next tool that reads it (state, captures, IK, physics, robot
  motion) first reloads once for all pending edits; reload:true reloads at once (status RELOADED). ars_recording_render,
  ars_view_visibility/coverage/change and ars_scene_object_model read the committed scene. ars_scene_write_evidence / ars_scene_write_records change only
  files the running scene never reads: they commit without a reload (status COMMITTED). Never edit scene files on disk, never touch the ARS source checkout.
- Camera, lighting and look edits reload in seconds and keep the simulation state.
- Model objects visible in source frames to their observed shape. Source and effort: an existing model first
  (library: kind "library"; then web search: kind "import", asset_source with licence), primitives for basic shapes, Blender for
  every other object or complex texture (kind "import" with its export dir), CadQuery only for dimension-exact parts; details in
  refs/scene.md#model-sources (ars_docs_read). Build in .agent/ with the ARS interpreter
  or stage files with ars_asset_stage. Run ars_asset_check before adding the object.
- Free objects inherit torsional and rolling friction. Declare material-specific MJCF coefficients when measured.
- Behaviour scripts: put the sidecar JSON and its `.py` together in `.agent/behaviors/<name>/`, then install both with `ars_scene_set_rules(behavior=".agent/behaviors/<name>/<name>.json")`, which places them in `behaviors/`; never in packs or `evidence/`.
- Git on the scene repository is done only by the ARS scene tools (commit, revert, ars_scene_revisions, ars_scene_diff).
- ars_scene_set_robots imports external robot packs and records framework paths through ${ARS_CATALOGUE_ROOT}. Pass the ars_robot_compose `manifest` (.agent/...) as is: it is copied into dependencies/. A verified composed robot sets the scene solver options (receipt `physics`).
- Place objects from measured poses: the support body pose from ars_state(entity) / ars_articulations, its geom sizes and
  body offsets from ars_scene_object_model(name) (MuJoCo sizes are half extents). Put the new object's lowest point (its
  ars_asset_check bbox_m min z) on the support surface, never inside it.
- After an agent reload the editor gives the control lease back to the page that held it (receipt `lease`); if it
  reports `dropped`, ask the user to take control again before the next write.
- A failed reload keeps the old scene; the pending edits are reverted by one new commit and the error names them. Undo is plain Git
  (ars_scene_revisions shows the timeline); there is no undo tool for scene revisions."""
# Appended to the session's rules when the session exposes the ARS interpreter (config ARS_AGENT_ARS_CLI, default on for the
# current single-tier sessions; the tier enforcement must turn it off for tier 3).
ARS_CLI_RULE = """- ARS_PYTHON (environment variable of your shell) is the ARS worker interpreter, with the ars package importable, e.g.
  "$env:ARS_PYTHON" -I -m ars assets check|pack ... (PowerShell) or "%ARS_PYTHON%" -I -m ars ... (cmd)."""

# name -> (capability class, result-field detail tags) (tags.py; docs/specs/agent-tiers.md, "Tag schema"). Every write
# result is the receipt below; refusals are ToolError (tag 'structure' when the text lists scene names).
SCENE_WRITE_FIELDS = {'GEN-07': 'meta', 'status': 'meta', 'commit': 'meta', 'parent': 'meta', 'request_id': 'meta', 'to': 'meta',
                      'carry': 'structure', 'timing_s': 'debug', 'lease': 'meta', 'pending': 'meta', 'checked': 'meta'}
# add_object / set_params also return the object's geoms whose contacts use a higher-priority (robot) geom's
# condim/friction/solref/solimp instead of their own (MuJoCo priority rule), when there are any.
OBJECT_WRITE_FIELDS = {**SCENE_WRITE_FIELDS, 'contact_overrides': 'structure', 'settled': 'world'}
# kind "library": the library record the object was copied from (id, status, licence, file count).
LIBRARY_FIELD = {'library': 'meta'}
SCENE_TOOL_TAGS = {
    'ars_cloth_state': ('scene-read', {**dict.fromkeys(('centroid','bbox','coverage','max_stretch','height','sets','contacts','leaves','particle_penetration_m',
                                                         'cloth_faces_penetrating_rigid_hulls',
                                                         'creases','layer_count','layer_count_max','flatness_m','panel_flatness_m','plane_rms_m',
                                                         'outline_extents_m','outline_rectangularity'),'world'),
                                     'film_state':'world','step':'meta','time_s':'meta','solver':'debug'}),
    'ars_scene_set_robots': ('scene-edit', {**SCENE_WRITE_FIELDS, 'phase': 'meta', 'physics': 'structure', 'controller_mode': 'structure', 'draw': 'structure'}),
    'ars_scene_set_cameras': ('scene-edit', {**SCENE_WRITE_FIELDS, 'rig': 'structure'}),
    'ars_scene_set_lighting': ('scene-edit', {**SCENE_WRITE_FIELDS, 'lighting': 'structure'}),
    'ars_scene_set_look': scene_look.tool_tag(SCENE_WRITE_FIELDS),
    'ars_scene_set_contamination': ('scene-edit', SCENE_WRITE_FIELDS),
    'ars_scene_set_liquids': ('scene-edit', SCENE_WRITE_FIELDS), 'ars_scene_set_films': ('scene-edit', SCENE_WRITE_FIELDS),
    'ars_scene_set_rules': ('scene-edit', {**SCENE_WRITE_FIELDS, 'behavior': 'structure'}),
    'ars_scene_set_ground': ('scene-edit', SCENE_WRITE_FIELDS),
    'ars_scene_set_deformables': ('scene-edit', {**SCENE_WRITE_FIELDS, 'cloth_report':'structure',
        'cloth_report.estimate':'debug'}),
    'ars_scene_write_evidence': ('scene-edit', {'status': 'meta', 'commit': 'meta', 'evidence': 'structure', 'removed_keys': 'structure', 'GEN-07': 'meta'}),
    'ars_scene_revisions': ('scene-history', {'schema': 'meta', 'repository': 'meta', 'head': 'history', 'running': 'history',
                                             'dirty': 'history', 'revisions': 'history', 'pending': 'history'}),
    'ars_scene_diff': ('scene-history', {'schema': 'meta', 'from': 'history', 'to': 'history', 'added': 'structure',
                                        'removed': 'structure', 'moved': 'structure', 'changed': 'structure',
                                        'params': 'structure', 'files': 'structure'}),
    # The scene-file placement of the object is world (tags.TAGS: placement); the rest is its model.
    'ars_scene_object_model': ('scene-read', {'schema': 'meta', 'name': 'meta', 'item': 'structure', 'item.position': 'world',
                                              'item.quaternion': 'world', 'item.initial_joints': 'structure', 'manifest': 'structure', 'entry': 'structure',
                                              'bytes': 'meta', 'truncated': 'meta', 'mjcf': 'structure'}),
    'ars_asset_stage': ('asset-build', {'path': 'meta', 'bytes': 'meta', 'sha256': 'meta'}),
    'ars_scene_write_records': ('scene-edit', {**SCENE_WRITE_FIELDS, 'files': 'meta'}),
    'ars_recording_render': ('scene-edit', {
        **dict.fromkeys(('schema', 'renderer', 'ray_traced', 'options', 'appearance', 'cameras', 'size', 'fps', 'speed',
                         'frames', 'renders', 'duration_s', 'status', 'summary', 'video_sha256', 'samples',
                         'samples_sha256', 'scene', 'renderer_choice'), 'meta'),
        'video': 'image-any', 'stills': 'image-any', 'content': 'image-any', 'problems': 'image-any', 'source': 'image-any',
        'view': 'meta', 'compare': 'image-any', IMAGE: 'image-any', **SECTION_TAGS,
        # Source-vs-render colour telemetry (image_content.colour): advice only, never a gate.
        'source[].colour': 'image-any', 'compare[].colour': 'image-any',
        'lighting_diagnostic': 'structure', 'geometry': 'structure', 'warnings': 'structure', 'stale': 'meta',
        **dict.fromkeys(('render_fps', 'video_fps', 'timings', 'device', 'provenance'), 'debug')}),
    'ars_view_visibility': ('scene-edit', {**dict.fromkeys(('schema', 'scene', 'samples', 'views', 'frames', 'objects', 'measures', 'moments', 'detail', 'out'), 'meta'), 'summary': 'world', 'worst': 'world', 'at_moments': 'world'}),
    'ars_view_coverage': ('scene-edit', {**dict.fromkeys(('schema', 'scene', 'samples', 'views', 'frames', 'objects', 'measures', 'moments', 'detail', 'out'), 'meta'), 'coverage': 'image-any', 'coverage_images': 'image-any'}),
    'ars_view_change': ('scene-edit', {**dict.fromkeys(('schema', 'scene', 'samples', 'views', 'frames', 'objects', 'measures', 'moments', 'detail', 'out'), 'meta'), 'change': 'image-any', 'tolerances': 'meta'}),
    'ars_asset_check': ('asset-build', {'done': 'meta', 'total': 'meta', 'results': 'structure', 'name': 'meta', 'build': 'meta', 'entry': 'structure', 'collision': 'structure',
                                       'collision.reminder': 'structure', 'samples': 'structure', 'files': 'structure', 'ok': 'meta', 'errors': 'meta', 'warnings': 'meta',
                                       'stats': 'structure', **LIBRARY_FIELD}),
    'ars_scene_add_object': ('scene-edit', {**OBJECT_WRITE_FIELDS, **LIBRARY_FIELD}),
    'ars_scene_drop': ('scene-edit', {**SCENE_WRITE_FIELDS, 'positions': 'world', 'stable': 'world', 'reason': 'world'}),
    'ars_scene_move_object': ('scene-edit', SCENE_WRITE_FIELDS),
    'ars_scene_remove_object': ('scene-edit', SCENE_WRITE_FIELDS),
    'ars_scene_set_params': ('scene-edit', OBJECT_WRITE_FIELDS),
    **CAMERA_FIT_TAGS,
}


def _input_hashes(root, path):
    files = [path] if path.is_file() else sorted(p for p in path.rglob('*') if p.is_file())
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def _digest_tree(path):
    path = Path(path)
    inputs = _input_hashes(path.parent if path.is_file() else path, path)
    digest = hashlib.sha256()
    for name, sha in inputs.items():
        digest.update(name.encode() + b'\0')
        digest.update(bytes.fromhex(sha))
    return digest.hexdigest()


def _last_json(text):
    """The JSON object the CLI prints last; libraries (Warp's banner on the --load check) may print before it."""
    text = (text or '').strip()
    starts = [0] if text.startswith('{') else []
    starts += [m.start() + 1 for m in re.finditer(r'\n\{', text)]
    for start in starts:
        try:
            return json.loads(text[start:])
        except ValueError:
            continue
    return None


WARNING_LINE = re.compile(r'\S.*:\d+: \w*Warning: ')


def _check_failure(output, limit=3000):
    """A failed scene check's output for the agent: the error line first, then the traceback tail without Python
    warnings (each warning line and the source line under it) or caret markers. Raw stderr led with a cut warning."""
    lines, kept = output.rstrip().splitlines(), []
    for i, line in enumerate(lines):
        if WARNING_LINE.match(line) or (i and WARNING_LINE.match(lines[i - 1]) and line.startswith(' ')):
            continue
        if line.strip() and not set(line.strip()) <= set('^~'):
            kept.append(line)
    if not kept:
        return 'the scene check exited without output'
    tail = '\n'.join(kept[:-1])[-limit:]
    return kept[-1] + ('\n' + tail if tail else '')


def _scene_bytes(scene):
    return (json.dumps(scene, indent=2) + '\n').encode()


def _record_library_source(out, name, result, source):
    """Write asset_source into the built sidecar (evidence/<name>.json) and drop the 'meshes without asset_source'
    warning the MJCF path gives a pack without one. A pack record's look becomes evidence/look/<name>.json."""
    from ars.world.assets.library.records import scene_look
    from ars.base.contracts.render.look import LOOK_DIR, normalize_look
    source = dict(source)
    look = source.pop('look', None)
    if look is not None:
        relative = (LOOK_DIR / f'{name}.json').as_posix()
        data = scene_look(look, name)
        try:
            normalize_look(data, name, scene_root=out)
        except ValueError as exc:  # the pack keeps its MTL colours; the agent can still write a look
            result.setdefault('warnings', []).append(f'library look not used: {exc}')
        else:
            (Path(out) / relative).parent.mkdir(parents=True, exist_ok=True)
            (Path(out) / relative).write_bytes((json.dumps(data, indent=2, sort_keys=True) + '\n').encode())
            if relative not in result.get('files', []):
                result['files'] = [*result.get('files', []), relative]
    sidecar = Path(out) / 'evidence' / f'{name}.json'
    if sidecar.is_file():
        data = json.loads(sidecar.read_text(encoding='utf-8'))
        sidecar.write_bytes((json.dumps({**data, 'asset_source': source}, indent=2, sort_keys=True) + '\n').encode())
    for report in (result, result.get('check') or {}):
        if isinstance(report.get('warnings'), list):
            report['warnings'] = [w for w in report['warnings'] if not (isinstance(w, dict) and w.get('code') == 'PACK-01')]
    result['library'] = dict(id=source['library_id'], license=source['license'], attribution=source['attribution'],
                             files=len(source['sha256']))


_EVIDENCE_MISSING = object()


def _unit_mount(camera):
    """A camera row with its mount quaternion normalised, as every pose input of these tools is (ars_scene_add_object,
    ars_scene_move_object); a malformed one is left for the camera contract to name."""
    mount = camera.get('mount') if isinstance(camera, dict) else None
    q = mount.get('quaternion') if isinstance(mount, dict) else None
    if not (isinstance(q, list) and len(q) == 4 and all(type(v) in (int, float) for v in q)):
        return camera
    return {**camera, 'mount': {**mount, 'quaternion': normalized([float(v) for v in q])}}


class SceneTools(SceneLineTools, PhysicsFieldTools, SourceCameraTools, ScenePreflight, CollisionJobs):
    """Mixin of ArsTools: needs `self.bridge.startup` (EditorStartup with config, interpreter, context, reloader)."""

    frozen_replay_paths = frozenset()

    def _check_replay_write(self, path):
        if path.resolve() in self.frozen_replay_paths:
            raise ToolError(f'{path} is frozen by a recorded replay trial; write final renders to new files under evidence/final/')

    # ---------- session ----------
    def _main_repo(self):
        from ars.base.project.scene_repo import SceneRepo, SceneRepoError
        config = getattr(getattr(self.bridge, 'startup', None), 'config', None)
        if config is None:
            raise ToolError('RELOAD_UNAVAILABLE: this editor was not started from a scene file')
        try:
            return SceneRepo.open(config)
        except SceneRepoError as exc:
            raise ToolError(f'SCENE_REPO: {exc}') from None

    def _repo(self):
        return self._line_repo() if on_line() else self._main_repo()

    def _model_repo(self):
        """The scene files behind the running scene: its repository, or the unpacked copy of a sealed scene."""
        config = getattr(getattr(self.bridge, 'startup', None), 'config', None)
        if on_line() or config is None or Path(config).suffix != '.arsscene':
            return self._repo()
        from ars.base.project.bundle import open_scene
        from ars.base.project.scene_repo import SceneRepo
        return SceneRepo.open(open_scene(config))

    def _reloader(self):
        startup = self.bridge.startup
        reloader = getattr(startup, 'reloader', None)
        if reloader is None:
            raise ToolError('RELOAD_UNAVAILABLE: this editor cannot reload its scene (no scene reloader)')
        if getattr(startup, 'status', None) != 'READY' or getattr(startup, 'owner', None) is None:
            raise ToolError('the ARS scene is not ready yet (editor startup or reload in progress)')
        if startup.checkpoint_mode.barrier:  # operation checkpoints bind one worker; boundary ones reload (scene_reload)
            raise ToolError('CHECKPOINTS_UNSUPPORTED: scene edits are not available with scene checkpoints')
        return reloader

    def scene_gate(self):
        """The editor's scene gate (SceneReloader.scene_gate; tools.CONCURRENCY says who holds it how); a bridge without a
        reloader (a bare worker) gets one of its own."""
        gate = getattr(getattr(getattr(self.bridge, 'startup', None), 'reloader', None), 'scene_gate', None)
        return gate if isinstance(gate, SceneGate) else self.__dict__.setdefault('_scene_gate', SceneGate())

    def _agent_dir(self, repo):
        from ars.base.project.scene_repo import SceneRepoError
        try:
            return repo.prepare_agent_dir()
        except SceneRepoError as exc:
            raise ToolError(str(exc), 'structure') from None

    def _inside_agent(self, repo, relative, *, must_exist=True):
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute() or '\\' in relative:
            raise ToolError('paths are relative to .agent/ with forward slashes')
        parts = (relative := relative.removeprefix('.agent/')).split('/')  # the folder named again: .agent/look/a.mp4 is look/a.mp4
        if any(not PART.fullmatch(p) or p in {'.', '..'} for p in parts) or parts[0] == BUILD_DIR:
            raise ToolError(f'path {relative!r}: parts must match [A-Za-z0-9_][A-Za-z0-9_.-]* (not {BUILD_DIR}/)')
        root = self._agent_dir(repo)
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise ToolError(f'path {relative!r} leaves .agent/')
        if must_exist and not path.exists():
            raise ToolError(f'.agent/{relative} does not exist; stage it with ars_asset_stage')
        return path

    async def _assets(self, *args):
        result, _ = await self._ars('assets', *args, cwd=getattr(self.bridge.startup.context, 'temporary', None))
        return result

    async def _ars(self, group, *args, cwd=None):
        """Run a CLI group in the worker interpreter and return its JSON result and diagnostics."""
        startup = self.bridge.startup
        command = [str(startup.interpreter), '-I', '-B', '-m', 'ars', group, *map(str, args)]

        env = {**os.environ, 'PYTHONDONTWRITEBYTECODE': '1'}

        def run():
            # The warm interpreter (warm_python, as the agent shell's ARS_PYTHON) runs the same call in a preloaded worker.
            command[0] = warm_python.interpreter(startup.interpreter)
            return watched_run(command, cwd=cwd, env=env).check_stall()
        started = time.monotonic()
        gpu = group in ('video', 'inspect', 'render-view', 'settle-start')
        try:
            async with (gpu_slot(GPU_SLOTS) if gpu else nullcontext()):
                result = await asyncio.to_thread(run)
        except Stalled as exc:
            raise ToolError(str(exc)) from None
        record = CALL_RECORD.get()
        if record is not None:
            record['receipts'].append({'command': command, 'stdout': result.stdout, 'stderr': result.stderr, 'returncode': result.returncode})
        for value in (_last_json(result.stdout), _last_json(result.stderr)):
            if isinstance(value, dict):
                if 'error' in value and value.get('status') == 'FAIL' and 'schema' not in value:
                    raise ToolError(f'{group} operation refused: ' + str(value['error']), tag='structure')
                return value, dict(elapsed_s=time.monotonic() - started, stderr_tail=result.stderr[-3000:], argv=command)
        raise ToolError(f'{group} operation failed: ' + (result.stderr or result.stdout)[-3000:], tag='structure')

    async def _build_spec(self, repo, name, spec, source, locks):
        resolved = dict(spec)
        digest = hashlib.sha256(json.dumps([name, spec, *([source] if source else [])], sort_keys=True).encode())
        inputs = {}
        for key in ('dir', 'file', 'blender', 'pieces'):
            if key in spec:
                path = self._inside_agent(repo, spec[key])
                resolved[key] = str(path)
                inputs.update(await asyncio.to_thread(_input_hashes, repo.root, path))
        digest.update(json.dumps(inputs, sort_keys=True).encode())
        root = self._agent_dir(repo) / BUILD_DIR
        target = root / f'{name}-{digest.hexdigest()[:16]}'
        # One build per target at a time (a later one reuses it, never removes it while read); other specs of the name
        # (a hull and its fit; L2b: an add waited 408 s on another spec's check) build at the same time.
        async with locks.setdefault(str(target), asyncio.Lock()):
            cached = target / 'result.json'
            if cached.is_file():
                return target / 'out', json.loads(cached.read_text(encoding='utf-8')), inputs
            if target.exists():
                shutil.rmtree(target, ignore_errors=True)
            target.mkdir(parents=True)
            (target / 'spec.json').write_text(json.dumps(resolved), encoding='utf-8')
            result = await self._assets('pack', target / 'spec.json', '--name', name, '--out', target / 'out', '--check')
            if source:
                await asyncio.to_thread(_record_library_source, target / 'out', name, result, source)
            (target / 'result.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
            return target / 'out', result, inputs

    async def _library_spec(self, repo, name, spec, record=None):
        """kind "library": copy the record's output into .agent/library/<name>/ (ars.world.assets.library.records) and return the
        import/mjcf spec built from it, with the asset_source to record. record: the catalogue row library_row checked."""
        from ars.world.assets.library import records as library
        record = record or await asyncio.to_thread(library_row, spec)
        scale = spec.get('scale', 1)
        relative = f'library/{name}'
        target = self._inside_agent(repo, relative, must_exist=False)

        def copy():
            staging = target.with_name(f'.{name}.{uuid.uuid4().hex[:8]}')
            try:
                kind, entry, row, source = library.copy_record(library.settings(), spec['id'], staging, spec.get('format'), row=record)
                with repo.agent_lock():
                    used = self._agent_used_bytes(self._agent_dir(repo), exclude=target)
                    if used > AGENT_TOTAL_LIMIT:
                        raise ToolError('.agent/ would exceed its 1 GiB budget; remove old inputs first')
                    shutil.rmtree(target, ignore_errors=True)
                    staging.rename(target)
                return kind, entry, row, source
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        try:
            kind, entry, row, source = await asyncio.to_thread(copy)
        except library.LibraryError as exc:
            raise ToolError(str(exc)) from None
        if kind == 'mjcf':
            if 'free' in spec: await asyncio.to_thread(apply_mjcf_free, target / entry, name, spec['free'])
            return dict(kind='mjcf', dir=relative, entry=entry), source
        built = dict(kind='import', file=f'{relative}/model.glb', scale=scale)
        if (target / library.RECORD_PIECES).is_dir():  # the record's qualified collision, not a new decomposition
            built['pieces'] = f'{relative}/{library.RECORD_PIECES}'
        if row.get('mass_guess_kg'):
            built['mass'] = row['mass_guess_kg'] * scale ** 3
        elif row.get('density_kg_m3'):
            built['density'] = row['density_kg_m3']
        if 'density' in spec:  # the agent's density replaces the record's mass guess
            built.pop('mass', None)
        built.update({k: spec[k] for k in ('free', 'density') if k in spec})
        if row.get('friction'):
            built['friction'] = list(row['friction'])
        return built, {**source, 'scale': scale}

    # ---------- reads ----------
    async def ars_scene_revisions(self, limit=20):
        line = on_line()
        repo = self._repo()
        current = None if line else getattr(getattr(self.bridge.startup, 'reloader', None), 'commit', None)
        rows = await asyncio.to_thread(repo.revisions, limit if type(limit) is int else 20, current)
        head = rows[0]['commit'] if rows else None
        batch = None if line else getattr(getattr(self.bridge.startup, 'reloader', None), 'deferred', None)
        return dict(schema='ars.scene-revisions.v1', repository=repo.root.name, head=head, running=current or head,
                    dirty=bool(await asyncio.to_thread(repo.dirty)), revisions=rows,
                    **({'pending': list(batch['commits'])} if batch else {}))

    async def ars_scene_diff(self, base='HEAD~1', head='HEAD'):
        repo = self._repo()
        from ars.base.project.scene_repo import SceneRepoError
        try:
            return await asyncio.to_thread(repo.diff, base, head)
        except SceneRepoError as exc:
            raise ToolError(str(exc)) from None

    async def ars_scene_object_model(self, name):
        repo = await asyncio.to_thread(self._model_repo)
        _, item = self._object(repo, name)

        def read():
            pack = resolve_reference(repo.root, item['pack'])
            manifest = json.loads(pack.read_text(encoding='utf-8'))
            root = resolve_reference(repo.root, item['source_root'])
            data = (root / manifest['entry']).read_bytes()
            return manifest, data
        try:
            manifest, data = await asyncio.to_thread(read)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ToolError(f'cannot read the model of {name!r}: {type(exc).__name__}: {exc}') from None
        return dict(schema='ars.scene-object-model.v1', name=name, item=item, manifest=manifest, entry=manifest.get('entry'),
                    bytes=len(data), truncated=len(data) > MODEL_LIMIT, mjcf=data[:MODEL_LIMIT].decode('utf-8', 'replace'))

    async def ars_asset_stage(self, path, text=None, base64=None, append=False):
        if (text is None) == (base64 is None):
            raise ToolError('give exactly one of text or base64')
        repo = self._repo()
        target = self._inside_agent(repo, path, must_exist=False)
        if target.suffix.lower() not in STAGE_SUFFIXES:
            raise ToolError(f'file type {target.suffix or "(none)"} not accepted; one of {sorted(STAGE_SUFFIXES)}')
        if text is not None:
            data = text.encode('utf-8')
        else:
            try:
                data = b64.b64decode(base64, validate=True)
            except (binascii.Error, ValueError):
                raise ToolError('base64 is not valid') from None
        if len(data) > STAGE_FILE_LIMIT:
            raise ToolError(f'{len(data)} bytes in one call; at most {STAGE_FILE_LIMIT} (use append=true for the rest)')

        def write():
            with repo.agent_lock():
                used = self._agent_used_bytes(self._agent_dir(repo))
                if not append and target.exists():
                    used -= target.stat().st_size
                if used + len(data) > AGENT_TOTAL_LIMIT:
                    raise ToolError('.agent/ would exceed its 1 GiB budget; remove old inputs first')
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('ab' if append else 'wb') as stream:
                    stream.write(data)
                return dict(path=path, bytes=target.stat().st_size, sha256=hashlib.sha256(target.read_bytes()).hexdigest())

        return await asyncio.to_thread(write)

    async def ars_checks(self, args):
        """The recon checks CLI with `args`, as the agent's shell runs it (its environment and folder). When the running
        revision is HEAD, the check world job of the run (`--world-request`) starts on the editor worker under the scene
        gate, and the CLI runs at once with that job (`--world-job`): its subprocess lanes and other modules overlap the
        job, and it reads the job's results when they are written. The gate is held (control mutex and shared: no reload,
        scene write or control call; read tools go on) until the job ends. The exit code and the output tail (stdout and
        stderr, as a shell shows them). A RUNNING answer carries the run's progress (ChecksProgress)."""
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise ToolError('args: the checks command line, a list of strings')
        service, startup = self.peer, self.bridge.startup
        # --reuse: a module whose inputs did not change since a run (this commit's or an earlier one's) keeps its
        # verdicts (agent_workflows_verified/checks/reuse.py)
        command = [str(startup.interpreter), '-m', 'ars.agent_workflows_verified.driver.checks', *args,
                   *([] if '--reuse' in args else ['--reuse']),
                   *([] if '--scene' in args or getattr(startup, 'config', None) is None else ['--scene', str(self._repo().root)])]
        env = {**os.environ, **service.sessions[CALL_ACCESS.get().session].backend.agent_env, 'ARS_PYTHON': str(startup.interpreter)}
        progress = checks_progress.ChecksProgress.attach()

        async def finish(argv, stall_s=PROGRESS_STALL_S):
            proc = start_watched(argv, cwd=service.config.cwd, env=env, combined=True)
            task = asyncio.create_task(asyncio.to_thread(watched_run, proc, stall_s=stall_s, on_line=progress.line))
            try:
                return (await asyncio.shield(task)).check_stall()
            except Stalled as exc:
                raise ToolError(str(exc)) from None
            finally:
                if proc.poll() is None:
                    await asyncio.to_thread(kill_tree, proc.pid, job_owner=proc)
                    await task

        def start(argv):
            return asyncio.create_task(finish(argv))

        if {'-h', '--help'} & set(args):  # help: the CLI once; no flush, no world request
            result = await start(command)
            return dict(exit_code=result.returncode, output=result.stdout[-CHECKS_OUTPUT:], world=None)
        await self.flush_scene('ars_checks')  # the checks bind to HEAD: pending deferred edits load first
        reloader = getattr(startup, 'reloader', None)
        request = None
        if reloader is not None:
            asked = await start(command + ['--world-request', str(startup.device)])
            stdout = asked.stdout
            if asked.returncode == USAGE_EXIT:  # a command line or workspace error: the full run stops at the same place
                return dict(exit_code=asked.returncode, output=stdout[-CHECKS_OUTPUT:], world=None)
            request = _last_json(stdout) if asked.returncode == 0 else None
        cli, world = await self._check_world(start, command, reloader, request) if isinstance(request, dict) else (None, None)
        if cli is None:
            cli = start(command)
        result = await cli
        if progress.commit and (run := CALL_RUN.get()) is not None:run.update(root=progress.root, commit=progress.commit)  # calls.stale
        return dict(exit_code=result.returncode, output=result.stdout[-CHECKS_OUTPUT:], world=str(world) if world else None)

    async def _check_world(self, start, command, reloader, request):
        """(the checks CLI started with the check world job `request` of this run, the job directory) once the job has
        ended on the editor worker, or (None, None): the running revision is not HEAD or the worker refuses the job. A
        job that cannot be followed stops the CLI."""
        device = str(self.bridge.startup.device)
        # Reloads, scene writes and control calls wait (the agent world never steps here); read tools go on: they read
        # the agent's world, which the job never touches, and the worker serves them between job slices.
        async with self.scene_gate().hold(False, control=True):
            if reloader.deferred is not None or reloader.commit != request['commit'] or request['commit'] != await asyncio.to_thread(self._repo().head):
                return None, None
            job = uuid.uuid4().hex
            payload = {k: v for k, v in request.items() if k != 'probes'}  # the probes are for the --world-job CLI only
            started, folder = await self.bridge.read('check_world', None, {'action': 'start', 'id': job, **payload}, folder=True)
            if started.get('status') != 'ACCEPTED':
                return None, None
            out = folder / 'check-world' / job
            cli = start(command + ['--world-job', json.dumps({'dir': str(out), 'device': device, **request})])
            try:
                while not cli.done() and (await self.bridge.read('check_world', None, {'action': 'result', 'timeout_s': 10}))['status'] == 'PENDING':
                    pass
            except BaseException:
                cli.cancel()
                await asyncio.gather(cli, return_exceptions=True)
                raise
        return cli, out

    async def ars_recording_render(self, out, samples=None, renderer='auto', cameras=None, stills=None, video=True,
                                   options=None, fps=None, speed=None, width=None, height=None, start=None, end=None,
                                   appearance=None, view='final', check_geometry=False, compare_frames=None, section=None):
        repo = self._repo()
        target = self._inside_agent(repo, out, must_exist=False)
        if section is not None:
            validate_section_call(target, section, dict(samples=samples, renderer=renderer, cameras=cameras, stills=stills,
                                                        options=options, fps=fps, speed=speed, width=width, height=height,
                                                        start=start, end=end, appearance=appearance, view=view,
                                                        check_geometry=check_geometry, compare_frames=compare_frames))
        elif target.suffix != '.mp4':
            raise ToolError('out must name an .mp4 file')
        rendering = self.__dict__.setdefault('_rendering', {})  # outs of renders still running (no file yet) -> task
        if target.exists() or (section is None and Path(str(target) + '.json').exists()) or target in rendering:
            raise ToolError(f'.agent/{out} exists; choose a new name')
        rendering[target] = asyncio.current_task()  # a records write naming its files waits for it (calls.renders_wait)
        try:
            if section is not None:
                return await render_section_view(self, repo, target, section, AGENT_TOTAL_LIMIT)
            return await self._render(repo, target, out, samples, renderer, cameras, stills, video, options, fps, speed, width,
                                      height, start, end, appearance, view, check_geometry, compare_frames)
        finally:
            rendering.pop(target, None)

    async def _render(self, repo, target, out, samples, renderer, cameras, stills, video, options, fps, speed, width, height,
                      start, end, appearance, view, check_geometry, compare_frames=None):
        source = Path(samples) if isinstance(samples, str) else None
        frames, extra = None, {}
        if compare_frames:  # decoded first: a bad frame number costs no render; a line worker reads the coordinator's inputs
            requests = compare_requests(compare_frames, cameras)
            if source and not stills:
                raise ToolError('compare_frames with samples needs stills')
            estimated = list(dict.fromkeys(frame for frame, camera in requests if camera == ESTIMATED))
            if estimated:  # each frame's estimated camera, added to this render only
                extra = await asyncio.to_thread(estimated_cameras, repo, estimated)
                requests = [(frame, extra[frame]['id'] if camera == ESTIMATED else camera) for frame, camera in requests]
            if not cameras and all(camera for _, camera in requests):  # render only the paired cameras
                cameras = list(dict.fromkeys(camera for _, camera in requests))
            elif cameras and extra:
                cameras = list(dict.fromkeys([*cameras, *(row['id'] for row in extra.values())]))
            frames = await asyncio.to_thread(video_frames, source_video(repo.workspace() or self._main_repo().workspace()),
                                             list(dict.fromkeys(frame for frame, _ in requests)))
        if samples is not None and (source is None or not source.is_absolute() or not source.exists()):
            raise ToolError('samples: absolute path of a samples file (*-samples.npz) or the run directory holding one')
        if type(video) is not bool or (source is not None and not video and not stills):
            raise ToolError('video is a boolean; video=false needs stills')
        if source is None and (stills or start is not None or end is not None):
            raise ToolError('stills, start and end need samples; without samples the start state renders once')
        args = [*([source] if source is not None else []), '--out', target, '--renderer', str(renderer),
                '--scene', repo.scene_json, '--scene-commit', (head := repo.head())]
        if (run := CALL_RUN.get()) is not None:run.update(root=str(repo.root), commit=head)  # calls.stale
        if not isinstance(options or {}, dict):
            raise ToolError('options maps renderer option names to integers or booleans')
        for name, value in (options or {}).items():
            if type(value) not in (int, bool):
                raise ToolError(f'option {name}: an integer or boolean')
            args += ['--option', f'{name}={str(value).lower() if type(value) is bool else value}']
        for camera in cameras or ():
            args += ['--camera', str(camera)]
        for row in extra.values():
            args += ['--extra-camera', json.dumps(row)]
        for seconds in stills or ():
            if type(seconds) not in (int, float):
                raise ToolError('stills are video seconds (numbers)')
            args += ['--still', seconds]
        for flag, value, kinds in (('--fps', fps, (int,)), ('--speed', speed, (int, float)), ('--width', width, (int,)),
                                   ('--height', height, (int,)), ('--start', start, (int, float)), ('--end', end, (int, float))):
            if value is not None:
                if type(value) not in kinds:
                    raise ToolError(f'{flag[2:]} must be a number')
                args += [flag, value]
        if appearance is not None:
            profile = Path(appearance) if isinstance(appearance, str) and Path(appearance).is_absolute() else None
            if profile is not None and not profile.is_file():
                raise ToolError(f'appearance {appearance} is not a file')
            args += ['--appearance', profile or self._inside_agent(repo, appearance)]
        if view not in ('final', 'physics'):
            raise ToolError('view: final or physics')
        if type(check_geometry) is not bool:
            raise ToolError('check_geometry is a boolean')
        args += ['--view', view] + (['--check-geometry'] if check_geometry else [])
        if not video:
            args.append('--no-video')
        root = self._agent_dir(repo)
        used = await asyncio.to_thread(self._agent_used_bytes, root)
        if used >= AGENT_TOTAL_LIMIT:
            raise ToolError('.agent/ is over its 1 GiB budget; remove old outputs first')
        target.parent.mkdir(parents=True, exist_ok=True)
        result, _ = await self._ars('video', *args, cwd=root)

        def local(path):
            path = Path(path)
            return path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
        result.pop('frame_samples', None)
        result['summary'] = local(str(target) + '.json')
        compared = await asyncio.to_thread(source_comparison, repo, result.get('stills') or [])
        if compared:
            result['source'] = compared
        if result.get('video'):
            result['video'] = local(result['video'])
        if frames:
            rows, blocks = await asyncio.to_thread(frame_pairs, frames, result.get('stills') or [], target, requests,
                                                   {row['id'] for row in extra.values()})
            result['compare'] = [{**row, 'path': local(row['path'])} for row in rows]
        result['stills'] = [{**row, 'path': local(row['path'])} for row in result.get('stills') or []]
        if frames and blocks:
            from .core import McpContent
            return McpContent([*blocks, dict(type='text', text=json.dumps(result))])
        return result

    async def _inspect(self, measures, out, samples=None, **request):
        """One `ars inspect` run of the committed scene (HEAD) into the new directory .agent/<out>/."""
        repo = self._repo()
        target = self._inside_agent(repo, out, must_exist=False)
        if target.exists():
            raise ToolError(f'.agent/{out} exists; choose a new name')
        if samples is not None and not (isinstance(samples, str) and Path(samples).is_absolute() and Path(samples).exists()):
            raise ToolError('samples: absolute path of a samples file (*-samples.npz) or the run directory holding one')
        if measures == ['change'] and not (samples and request.get('goals')):
            raise ToolError('ars_view_change needs samples and goals')
        target.mkdir(parents=True)
        request = {k: v for k, v in request.items() if v is not None}
        request.update(measures=measures, samples=samples, out=str(target), scene=str(repo.scene_json), scene_commit=repo.head(),
                       device=self.bridge.startup.device)
        path = target / 'request.json'
        path.write_text(json.dumps(request), encoding='utf-8')
        result, _ = await self._ars('inspect', path, cwd=self._agent_dir(repo))
        detail = target / 'inspect.json'
        detail.write_text(json.dumps(result), encoding='utf-8')
        root = self._agent_dir(repo)
        for row in [*result.get('change', ()), *result.get('coverage_images', ())]:
            for key in ('crops', 'path'):
                if key in row:
                    row[key] = Path(row[key]).relative_to(root).as_posix()
        result.pop('provenance', None)
        result.pop('visibility', None)
        return dict(result, detail=detail.relative_to(root).as_posix(), out=out)

    async def ars_view_visibility(self, out, **request):
        return await self._inspect(['visibility'], out, **request)

    async def ars_view_coverage(self, out, **request):
        if not any(request.get(k) for k in ('at', 'every', 'goals')):
            request['at'] = [0, -1]
        return await self._inspect(['coverage'], out, **request)

    async def ars_view_change(self, out, **request):
        return await self._inspect(['change'], out, **request)

    # ---------- writes ----------
    async def _scene_write(self, tool, title, detail, prepare, apply, subject, *, unchanged_ok=False, checked=None):
        """The one write sequence. `prepare(repo)` (before the write) returns a context or raises ToolError;
        `apply(repo, context)` edits the working tree under the lock. unchanged_ok: an edit that changes nothing returns
        status UNCHANGED (commit HEAD) instead of an error (evidence and records rewritten with the same bytes).
        checked: what `prepare` checked before the commit (text, or a function of the context), returned with DEFERRED."""
        if on_line():
            return await self._line_scene_write(tool, prepare, apply, subject, unchanged_ok=unchanged_ok, checked=checked)
        startup = self.bridge.startup
        reloader = self._reloader()
        repo = self._repo()
        from ars.base.project.scene_repo import SceneRepoError
        try:
            await asyncio.to_thread(repo.require_clean)
        except SceneRepoError as exc:
            raise ToolError(str(exc)) from None
        base = await asyncio.to_thread(repo.head)
        if base is None:
            raise ToolError('scene repository has no commit yet')
        # A reload:false batch: {base: the running revision, commits: its deferred edits, head: its last commit}.
        batch = getattr(reloader, 'deferred', None)
        running = batch['head'] if batch else getattr(reloader, 'commit', None)
        if running is not None and running != base:
            # Another scene write committed and is still reloading (it holds the lock): wait for it, then compare again.
            lock = repo.lock(LOCK_TIMEOUT)
            try:
                await asyncio.to_thread(lock.__enter__)
                lock.__exit__(None, None, None)
            except SceneRepoError as exc:
                raise ToolError(f'{exc}; another scene write is still running: retry when it has returned') from None
            base, batch = await asyncio.to_thread(repo.head), getattr(reloader, 'deferred', None)
            running = batch['head'] if batch else getattr(reloader, 'commit', None)
        if running is not None and running != base:
            try:  # commits of records only (e.g. rec note) leave the running worker on this revision
                behind = await asyncio.to_thread(repo.git, 'diff', '--name-only', '--no-renames', running, base)
            except SceneRepoError:
                behind = None
            if behind is None or not all(map(worker_unread, behind.splitlines())):
                raise ToolError(f'scene repository HEAD {base[:12]} is not the running revision {running[:12]} (a commit whose '
                                'reload never finished: a framework error); nothing was written. Note it in log.md and ask '
                                'the user to restart the editor')
            if batch:
                batch['head'] = base
            else:
                reloader.commit = base
        args = CALL_ARGUMENTS.get()
        expected = (args or {}).get('expected_head')
        if expected is not None and (changed := await asyncio.to_thread(
                head_conflict, repo, expected, base, object_targets(tool, args), tool=tool, arguments=args)):
            raise conflict(expected, base, changed)
        # Deferred by default; `reload: true` reloads now (over any pending batch).
        defer = tool in DEFERRABLE and (CALL_ARGUMENTS.get() or {}).get('reload') is not True
        start = batch['base'] if batch else base  # the revision the running worker was built from
        config_sha = startup.owner.revision['config_sha256']
        context = await prepare(repo)
        if await self.bridge.control(None) is None:
            raise ToolError(LEASE_TEXT)
        if callable(detail):
            detail = detail(context)
        if not self.auto_approved(tool, CALL_ARGUMENTS.get()):
            answer = await self.ask(tool, title, detail, CALL_ARGUMENTS.get())
            if answer is not True:  # 'interrupted' / 'withdrawn' / 'timeout' are not approvals either
                raise ToolError(REFUSED.get(answer, REFUSED['declined']))
        request = 'agent-' + uuid.uuid4().hex[:24]
        # ArsTools._call holds the scene gate exclusively (tools.CONCURRENCY), except while the user decides (suspended).
        lock = repo.lock(LOCK_TIMEOUT)
        try:
            await asyncio.to_thread(lock.__enter__)
        except SceneRepoError as exc:
            raise ToolError(str(exc)) from None
        try:
            if await asyncio.to_thread(lambda: repo.head() != base or bool(repo.dirty())):
                raise (conflict(expected, await asyncio.to_thread(repo.head), ['changed while waiting for approval']) if expected is not None
                       else ToolError('the scene repository changed while waiting for approval; nothing was written'))
            if getattr(reloader, 'deferred', None) is not batch:  # a flush reloaded the batch during confirmation
                batch = reloader.deferred
                start = batch['base'] if batch else base
            async with reloader.scene_edit() as snapshot:
                try:
                    # Authored state changes only by the tool's own intent (e.g. set_params "<joint>.initial"); the live
                    # joint state (a trial's end state, a hand-moved drawer) stays runtime state and is only carried.
                    event_fields = await asyncio.to_thread(apply, repo, context)
                    await asyncio.to_thread(repo.ensure_gitignore)
                    made = await asyncio.to_thread(repo.commit, subject, {'ARS-Tool': tool, 'ARS-Request': request,
                                                                           'ARS-Parent-Config': config_sha})
                except BaseException as exc:
                    await asyncio.to_thread(self._discard, repo)
                    if isinstance(exc, SceneRepoError):  # commit refusals (scene references) are the agent's to fix
                        raise ToolError(str(exc), 'structure') from None
                    raise
                if made is None:
                    if unchanged_ok:
                        return dict(status='UNCHANGED', commit=base, parent=base, request_id=request,
                                    lease=dict(policy='kept', state='kept'))
                    raise ToolError('the edit changes nothing')
                event = {'kind': 'edit', 'base': base, 'rationale': subject, 'commit': made['commit'], 'tree': made['tree'],
                         'tool': tool, 'request_id': request, **(event_fields or {})}
                changed = await asyncio.to_thread(repo.git, 'diff', '--name-only', '--no-renames', base, made['commit'])
                if all(map(worker_unread, changed.splitlines())):
                    # Records only: the running worker is this revision already (a reload would rebuild the same worker).
                    if batch:
                        batch['head'] = made['commit']
                    else:
                        reloader.commit = made['commit']
                    receipt = {'status': 'COMMITTED', 'to': {'commit': made['commit'], 'config_sha256': config_sha}, 'lease': {'policy': 'kept'}}
                    record = CALL_RECORD.get()
                    if record is not None:
                        record['receipts'].append(receipt)
                    gate = {'reload': 'not needed', 'request_id': request}
                    await asyncio.to_thread(repo.record_event, {**event, 'status': 'ok', 'gate': gate}, made['patch'])
                    return self._write_result(made, base, request, receipt, dict(policy='kept', state='kept'))
                if defer:
                    batch = batch or {'base': base, 'commits': []}
                    batch['commits'].append(made['commit']); batch['head'] = made['commit']
                    reloader.deferred = batch
                    receipt = {'status': 'DEFERRED', 'to': {'commit': made['commit'], 'config_sha256': config_sha},
                               'lease': {'policy': 'kept'}}
                    record = CALL_RECORD.get()
                    if record is not None:
                        record['receipts'].append(receipt)
                    gate = {'reload': 'deferred', 'request_id': request}
                    await asyncio.to_thread(repo.record_event, {**event, 'status': 'ok', 'gate': gate}, made['patch'])
                    return dict(self._write_result(made, base, request, receipt, dict(policy='kept', state='kept')),
                                pending=len(batch['commits']), **({'checked': checked(context) if callable(checked) else checked}
                                                                   if checked else {}))
                if batch:
                    changed = await asyncio.to_thread(repo.git, 'diff', '--name-only', '--no-renames', start, made['commit'])
                render = await asyncio.to_thread(render_only, repo, start, made['commit'], changed.splitlines())
                try:
                    receipt = await reloader.reload(request, {'carry': 'unchanged', 'expected_config_sha256': config_sha}, origin='agent',
                                                    snapshot=snapshot, render_only=render)
                except Exception as exc:
                    receipt = {'status': 'FAILED', 'error': {'code': 'RELOAD_FAILED', 'message': f'{type(exc).__name__}: {exc}'}}
                record = CALL_RECORD.get()
                if record is not None:
                    record['receipts'].append(receipt)
                gate = {'reload': receipt.get('status'), 'request_id': request}
                if batch:
                    gate['batch'] = batch['commits']
                if receipt.get('status') != 'RELOADED':
                    error = receipt.get('error') or {}
                    also = list(reversed(batch['commits'])) if batch else []
                    reverted = await asyncio.to_thread(repo.revert, made['commit'], f"{error.get('code')}: {error.get('message')}",
                                                       {'ARS-Request': request}, also)
                    reloader.deferred = None
                    if getattr(reloader, 'commit', None) == start and await asyncio.to_thread(lambda: repo.tree(reverted) == repo.tree(start)):
                        reloader.commit = reverted
                    if batch:  # the deferred edits replay (status ok), so this edit and the batch revert replay too
                        await asyncio.to_thread(repo.record_event, {**event, 'status': 'ok', 'gate': {**gate, 'revert': reverted}},
                                                made['patch'])
                        patch = await asyncio.to_thread(repo.git, 'diff', '--full-index', made['commit'], reverted, binary=True)
                        await asyncio.to_thread(repo.record_event, {
                            'kind': 'edit', 'base': made['commit'], 'rationale': 'revert of the reload:false batch', 'commit': reverted,
                            'tree': await asyncio.to_thread(repo.tree, reverted), 'tool': tool, 'request_id': request,
                            'status': 'ok', 'gate': {'reload': 'reverted', 'reverts': [made['commit'], *also]}}, patch)
                    else:
                        await asyncio.to_thread(repo.record_event, {**event, 'status': 'rejected', 'gate': {**gate, 'revert': reverted}},
                                                made['patch'])
                    raise ToolError(json.dumps(dict(status=receipt.get('status'), error=error, commit=made['commit'], reverted_by=reverted,
                                                    **({'batch_reverted': also} if also else {}),
                                                    note='the old scene keeps running; the edit was reverted by a new commit'),
                                               ensure_ascii=False))
                await asyncio.to_thread(repo.record_event, {**event, 'status': 'ok', 'gate': gate}, made['patch'])
        finally:
            lock.__exit__(None, None, None)
        return self._write_result(made, base, request, receipt, await self._lease_after(receipt))

    @staticmethod
    def _write_result(made, base, request, receipt, lease):
        log_feedback = {'GEN-07': made['GEN-07']} if 'GEN-07' in made else {}
        return dict(**log_feedback, status=receipt['status'], commit=made['commit'], parent=base, request_id=request,
                    to={k: (receipt.get('to') or {}).get(k) for k in ('index', 'commit', 'dirty', 'config_sha256', 'session_id')},
                    carry=receipt.get('carry'), timing_s=round(float((receipt.get('timing') or {}).get('total_s') or 0), 2),
                    lease=lease)

    async def flush_scene(self, tool):
        """Reload the running scene once over the pending (deferred) edits before `tool` reads it; nothing to do without
        them. Exclusive: under the scene gate (exclusive), the scene repository lock and the reloader's command gate
        like a write. A failed reload reverts the whole batch with one new commit (as a failed write over a batch does) and
        raises a ToolError naming the pending edits; `tool` does not run. After it the running revision is HEAD."""
        reloader = getattr(getattr(self.bridge, 'startup', None), 'reloader', None)  # none on a bare worker bridge
        if not isinstance(getattr(reloader, 'deferred', None), dict):  # nothing pending
            return None
        async with self.scene_gate().exclusive():
            batch = reloader.deferred
            if not batch:  # another call flushed it meanwhile
                return None
            repo = self._repo()
            from ars.base.project.scene_repo import SceneRepoError
            lock = repo.lock(LOCK_TIMEOUT)
            try:
                await asyncio.to_thread(lock.__enter__)
            except SceneRepoError as exc:
                raise ToolError(f'{exc}; pending scene edits could not reload, {tool} did not run') from None
            try:
                if reloader.deferred is not batch:
                    return None
                head = await asyncio.to_thread(repo.head)
                if head != batch['head']:  # only records-only commits may follow the batch (_scene_write keeps them so)
                    behind = await asyncio.to_thread(repo.git, 'diff', '--name-only', '--no-renames', batch['head'], head)
                    if not all(map(worker_unread, behind.splitlines())):
                        raise ToolError(f'scene repository HEAD {head[:12]} is not the pending batch head {batch["head"][:12]} '
                                        '(a framework error); note it in log.md and ask the user to restart the editor')
                    batch['head'] = head
                pending = [dict(commit=c, subject=(await asyncio.to_thread(repo.git, 'log', '-1', '--format=%s', c)).strip())
                           for c in batch['commits']]
                config_sha = self.bridge.startup.owner.revision['config_sha256']
                request = 'agent-' + uuid.uuid4().hex[:24]
                async with reloader.scene_edit() as snapshot:
                    changed = await asyncio.to_thread(repo.git, 'diff', '--name-only', '--no-renames', batch['base'], head)
                    render = await asyncio.to_thread(render_only, repo, batch['base'], head, changed.splitlines())
                    try:
                        receipt = await reloader.reload(request, {'carry': 'unchanged', 'expected_config_sha256': config_sha},
                                                        origin='agent', snapshot=snapshot, render_only=render)
                    except Exception as exc:
                        receipt = {'status': 'FAILED', 'error': {'code': 'RELOAD_FAILED', 'message': f'{type(exc).__name__}: {exc}'}}
                    record = CALL_RECORD.get()
                    if record is not None:
                        record['receipts'].append({**receipt, 'flush': tool})
                    if receipt.get('status') in ('REJECTED', 'BUSY'):  # not tried (a trial, another reload): kept pending
                        raise ToolError(f"pending scene edits could not reload now ({(receipt.get('error') or {}).get('message')}); "
                                        f'they stay committed and pending, {tool} did not run: retry it')
                    if receipt.get('status') != 'RELOADED':
                        error = receipt.get('error') or {}
                        commits = list(reversed(batch['commits']))
                        reverted = await asyncio.to_thread(repo.revert, commits[0], f"{error.get('code')}: {error.get('message')}",
                                                           {'ARS-Request': request}, commits[1:])
                        reloader.deferred = None
                        if getattr(reloader, 'commit', None) == batch['base'] and await asyncio.to_thread(
                                lambda: repo.tree(reverted) == repo.tree(batch['base'])):
                            reloader.commit = reverted
                        patch = await asyncio.to_thread(repo.git, 'diff', '--full-index', head, reverted, binary=True)
                        await asyncio.to_thread(repo.record_event, {
                            'kind': 'edit', 'base': head, 'rationale': 'revert of the pending scene edits', 'commit': reverted,
                            'tree': await asyncio.to_thread(repo.tree, reverted), 'tool': tool, 'request_id': request,
                            'status': 'ok', 'gate': {'reload': 'reverted', 'reverts': commits, 'flush': tool}}, patch)
                        raise ToolError(json.dumps(dict(
                            status=receipt.get('status'), error=error, pending=pending, reverted_by=reverted,
                            note=f'the pending scene edits did not load: all of them were reverted by one new commit and the '
                                 f'old scene keeps running; {tool} did not run. Redo the edits you still want (ars_scene_diff '
                                 f'{reverted[:12]}~1 {reverted[:12]} shows them), then call {tool} again'), ensure_ascii=False),
                            'structure')
                    if getattr(reloader, 'commit', None) != await asyncio.to_thread(repo.head):
                        raise ToolError(f'after the reload the running revision {str(reloader.commit)[:12]} is not HEAD (a '
                                        f'framework error); {tool} did not run. Note it in log.md and ask the user to restart the editor')
            finally:
                lock.__exit__(None, None, None)
        await self._lease_after(receipt)
        return receipt

    async def _with_overrides(self, receipt, *names):
        """The write receipt plus the object's contact overrides (report only); a deferred edit is not loaded yet, and a
        worker line has no live scene (the editor runs the coordinator's HEAD, where that name may still be a proxy)."""
        if receipt.get('status') == 'DEFERRED' or (receipt.get('lease') or {}).get('policy') == 'line':
            return receipt
        state = await self.bridge.state()
        result = await self.bridge.read('command', {'schema': 'ars.command.v1', 'request_id': 'agent-' + uuid.uuid4().hex,
                                                    'generation': state['generation'], 'name': 'contact_overrides', 'payload': {}})
        prefixes = tuple(name + '/' for name in names)
        rows = [row for row in result.get('data') or [] if row['shape'].startswith(prefixes)]
        return {**receipt, 'contact_overrides': rows} if rows else receipt

    async def _lease_after(self, receipt):
        """'regranted' when the page holds the lease again on the new worker, else 'dropped' (the user takes control);
        'kept' after a render-only reload (same worker)."""
        policy = (receipt.get('lease') or {}).get('policy', 'drop')
        if policy == 'kept':
            return dict(policy=policy, state='kept')
        if policy == 'regrant':
            deadline = asyncio.get_running_loop().time() + LEASE_WAIT_S
            while asyncio.get_running_loop().time() < deadline:
                if await self.bridge.control(None) is not None:
                    return dict(policy=policy, state='regranted')
                await asyncio.sleep(.2)
        return dict(policy=policy, state='dropped',
                    next='ask the user to click Take control in the editor before the next write')

    async def ars_scene_write_records(self, files=None, append=None):
        files = files or {}
        if not isinstance(files, dict) or not (files or isinstance(append, str) and append.strip()):
            raise ToolError(records_refusal('files must be a nonempty object, or append a nonempty text'))
        repo = self._repo()
        plan = {}
        for destination, relative in files.items():
            source = self._record_source(repo, relative)
            parts = destination.split('/') if isinstance(destination, str) else []
            if destination == 'log.md':
                if source.suffix != '.md':
                    raise ToolError(records_refusal('log.md comes from a .md file'))
            elif not (len(parts) == 3 and parts[:2] == ['evidence', 'final'] and PART.fullmatch(parts[2])
                      and Path(parts[2]).suffix.lower() in RECORD_SUFFIXES):
                hint = ' (use ars_scene_set_look for evidence/look/ files)' if isinstance(destination, str) and destination.startswith('evidence/look/') else ''
                raise ToolError(records_refusal(f'destination {destination!r} is not log.md or evidence/final/<name> (one file name, no folders){hint}'))
            if source.stat().st_size > RECORD_FILE_LIMIT:
                raise ToolError(f'{relative} exceeds {RECORD_FILE_LIMIT // 1024 ** 2} MiB')
            plan[destination] = source

        async def prepare(repo):
            for destination in plan:
                self._check_replay_write(repo.root / destination)
            data = {destination: source.read_bytes() for destination, source in plan.items()}
            if append:  # one entry at the end of the given or the committed log.md
                old = data.get('log.md', (repo.root / 'log.md').read_bytes() if (repo.root / 'log.md').is_file() else b'')
                data['log.md'] = (old.rstrip(b'\n') + b'\n' if old.strip() else b'') + append.strip('\n').encode('utf-8') + b'\n'
            by_hash = {hashlib.sha256(raw).hexdigest(): name for name, raw in data.items()}
            for name, raw in list(data.items()):
                if not name.endswith('.json'):
                    continue
                record = json.loads(raw)
                if not isinstance(record, dict) or record.get('schema') != 'ars.recording-video.v1':
                    continue
                for field in ('samples', 'video'):
                    digest = record.get(field + '_sha256')
                    if digest in by_hash:
                        record[field] = by_hash[digest]
                    elif record.get(field):  # not committed (look stills need no video): no path seal cannot pack
                        record[field] = None
                for still in record.get('stills', []):
                    if still['sha256'] in by_hash:
                        still['path'] = by_hash[still['sha256']]
                if record.get('provenance', {}).get('commit'):
                    record.update(scene='scene.json')
                    record['provenance']['source'] = 'scene.json'
                data[name] = _scene_bytes(record)
            if 'log.md' in data:
                old = repo.root / 'log.md'
                kept = old.read_text(encoding='utf-8').splitlines() if old.is_file() else []
                new = set(data['log.md'].decode('utf-8', 'replace').splitlines())
                lost = [line for line in kept if line.startswith(DRIVER_LINE) and line not in new]
                if lost:
                    raise ToolError('log.md must keep the driver lines of the committed log.md; missing: '
                                    + json.dumps(lost[:3], ensure_ascii=False), 'structure')
            return data

        def apply(repo, data):
            for destination, raw in data.items():
                path = repo.root / destination
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(raw)

        names = sorted({*plan, *(['log.md'] if append else [])})
        result = await self._scene_write('ars_scene_write_records', 'Submit the reconstruction record', ', '.join(names), prepare, apply,
                                         'ars: records ' + ','.join(names), unchanged_ok=True)
        return dict(result, files={name: hashlib.sha256((repo.root / name).read_bytes()).hexdigest()[:12] for name in names})

    def _record_source(self, repo, relative, *, refuse=records_refusal, kind='meta'):
        """A staged source: relative to .agent/ (checked by _inside_agent), or an absolute path resolving inside
        .agent/ or the editor run's records directory (`startup.context.path`). Shared by write_records and set_look."""
        if not isinstance(relative, str) or not relative:
            raise ToolError(refuse(f'source {relative!r} is not a path'), kind)
        path = Path(relative)
        if path.is_absolute():
            agent = self._agent_dir(repo)
            run_dir = getattr(getattr(self.bridge.startup, 'context', None), 'path', None)
            resolved = path.resolve()
            if resolved.is_relative_to(agent):
                relative = resolved.relative_to(agent).as_posix()
            elif run_dir is not None and resolved.is_relative_to(Path(run_dir).resolve()):
                if not resolved.is_file():
                    raise ToolError(refuse(f'source {relative} is not a file'), kind)
                return resolved
            else:
                raise ToolError(refuse(f'source {relative!r} resolves outside .agent/ and the run records directory'), kind)
        try:
            source = self._inside_agent(repo, relative.replace('\\', '/'))
        except ToolError as exc:
            raise ToolError(refuse(f'source {relative!r}: {exc}'), kind) from None
        if not source.is_file():
            raise ToolError(refuse(f'.agent/{relative} is not a file'), kind)
        return source

    @staticmethod
    def _discard(repo):
        """Drop an uncommitted edit (tracked changes and new files; ignored .agent/ untouched)."""
        repo.git('reset', '-q', '--hard', 'HEAD', '--')
        repo.git('clean', '-q', '-f', '-d')

    def _object(self, repo, name):
        scene = repo.scene()
        items = scene.get(COLLECTION)
        found = [i for i in items or [] if isinstance(i, dict) and i.get('name') == name]
        if not found:
            known = [i.get('name') for i in items or [] if isinstance(i, dict)]
            raise ToolError(f'no scene object {name!r}; objects: {known}', 'structure')
        return scene, found[0]

    def _write_scene(self, repo, scene):
        repo.scene_json.write_bytes(_scene_bytes(scene))

    async def _scene_fields(self, tool, fields, *, cloth_report=None, surface_assets=None, note=None, install=None):
        def write_surfaces(root):
            if surface_assets:
                folder = root / 'surfaces'
                folder.mkdir(exist_ok=True)
                for filename, data in surface_assets.items():
                    (folder / filename).write_bytes(data)

        async def prepare(repo):
            from ars.base.project.loading import load_project
            current = load_project(repo.scene_json)[0]
            if fields.get('camera_rig'):
                from ars.base.contracts.render.camera import CameraRig, camera_size_problems
                rig = CameraRig.from_dict(fields['camera_rig'], current.model_robots)
                if problems := list(camera_size_problems((c.id, c.width, c.height) for c in rig.cameras)):
                    raise ToolError('; '.join(problems), 'structure')
            candidate = current.to_dict()
            candidate.pop('initial_checkpoint', None)
            candidate.update(fields)
            if install and install.fields: candidate['behavior'] = install.resolved  # scene_behavior.Install
            if fields.get('lighting') is not None:  # the candidate file lies in .agent/: resolve against the scene
                from ars.base.project.loading import resolve_lighting
                candidate['lighting'] = resolve_lighting(fields['lighting'], repo.scene_json)
            if 'robots' in fields:
                candidate.pop('model_robots', None)
                candidate['robots'] = [dict(r, pack=str(resolve_reference(repo.root, r['pack'])),
                                            source_root=str(resolve_reference(repo.root, r['source_root'])))
                                       for r in fields['robots']]
            work = self._agent_dir(repo) / BUILD_DIR / ('scene-' + uuid.uuid4().hex[:12])
            work.mkdir(parents=True)
            write_surfaces(work)
            path = work / 'scene.json'
            path.write_bytes(_scene_bytes(candidate))
            if on_line():
                return 'line headless compile'
            from ars.base.contracts.scene.config import RENDER_FIELDS
            batch = getattr(self._reloader(), 'deferred', None)
            if set(fields) <= set(RENDER_FIELDS) and (batch is None or await asyncio.to_thread(same_physics, repo, batch['base'])):
                # Render fields on the running scene's physics (no reload:false batch, or one of render edits only): the
                # running worker binds them (worker render_check) instead of a CPU compile of the whole scene.
                try:
                    checked = await self.bridge.read('render_check', None, {'definition': str(path)})
                except (ValueError, OSError) as exc:  # e.g. the candidate does not load
                    raise ToolError(f'scene check refused: {exc}', 'structure') from None
                if checked.get('status') != 'READY':
                    raise ToolError('scene check refused: ' + str(checked.get('error')), 'structure')
                return 'render fields bound on the running scene'
            startup = self.bridge.startup
            command = [str(startup.interpreter), '-I', '-B', '-c',
                       'import sys; from ars.app.runtime.reload.scene_reload import validate_candidate; '
                       'validate_candidate(*sys.argv[1:])', str(path), str(startup.context.cache)]
            if cloth_report is not None:command.append('cloth')
            try:
                result = await asyncio.to_thread(watched_run, command, cwd=startup.context.temporary)
                result.check_stall()
            except Stalled as exc:
                raise ToolError(str(exc)) from None
            if result.returncode:
                raise ToolError('scene check refused: ' + _check_failure(result.stderr or result.stdout), 'structure')
            if cloth_report is not None:
                cloth_report['pads'] = json.loads(next(line.removeprefix('CLOTH_PADS=') for line in result.stdout.splitlines() if line.startswith('CLOTH_PADS=')))
            return 'scene compile'

        def apply(repo, context):
            write_surfaces(repo.root)
            if install: install.apply(repo)
            scene = repo.scene()
            scene.update(fields)
            for key in ('behavior', 'lighting', 'cloth_uipc', 'thermal'):
                if key in fields and fields[key] is None:scene.pop(key)
            if 'robots' in fields:
                from ars.base.project.bundle import import_robot
                from ars.world.robots.manager import RobotManager
                for robot in scene['robots']:
                    import_robot(robot, repo.root, robot_manager=RobotManager)
                scene.pop('model_robots', None)
            self._write_scene(repo, scene)

        receipt = await self._scene_write(tool, tool, json.dumps(fields, ensure_ascii=False), prepare, apply,
                                          'ars: set ' + ', '.join(fields) + (f' ({note})' if note else ''), checked=lambda context: context)
        if cloth_report is not None:receipt['cloth_report'] = cloth_report
        return receipt

    async def ars_scene_set_robots(self, robots=None, draw=None):
        from ars.base.contracts.validate import object_fields
        from ars.base.contracts.robots.pack import read_manifest
        from ars.base.contracts.scene.repo import FRAMEWORK_ROOT
        from ars.world.robots.library.catalog import pack_source_root
        from ars.world.robots.library.provision import with_mode
        if draw is not None:
            if robots is not None:
                raise ToolError('draw and robots are separate calls: draw first, then set the drawn robot')
            return await self._robot_draw(draw)
        if not isinstance(robots, list):
            raise ToolError('robots must be a list')
        root = self._repo().root
        present = {r.get('name'): r for r in self._repo().scene().get('robots') or []}
        instances = []
        for row in robots:
            object_fields(row, {'name', 'pack', 'base_pose', 'placement', 'base', 'fallback_reason', 'source_root', 'initial_joints', 'initial_ctrl', 'ik', 'controller_mode'}, 'robot')
            if 'base' in row and row['base'] is not None and not isinstance(row['base'], str):
                raise ToolError('robot base must be a mode string (e.g. "dynamic_planar" or "fixed"), not an object', 'structure')
            pose = row['placement'] if 'placement' in row else row['base_pose']
            object_fields(pose, {'position', 'quaternion'}, 'base_pose')
            pack = resolve_reference(root, row['pack'])
            try:
                configuration, _ = read_manifest(pack)
            except OSError as exc:
                raise ToolError(f'cannot read robot pack: {exc}', 'structure') from None
            source = (resolve_reference(root, row['source_root']) if 'source_root' in row else
                      pack_source_root(pack, configuration['source'], repo=os.environ.get(FRAMEWORK_ROOT)))
            old = present.get(row.get('name'))
            if 'controller_mode' in row:
                pass
            elif old and (kept := resolve_reference(root, old['pack'])).is_file() and kept.read_bytes() == pack.read_bytes():
                row = row | {k: old[k] for k in ('controller_mode',) if k in old}  # the robot stays: so does its servo
            else:
                row = with_mode(row, pack.parent)
            instances.append({k: v for k, v in row.items() if k not in {'base_pose', 'placement', 'pack', 'source_root'}} |
                             dict(pack=stored_reference(root, pack),
                                  source_root=stored_reference(root, source),
                                  position=pose['position'], quaternion=pose.get('quaternion', [0, 0, 0, 1])))
        self._drawn_only(self._repo(), instances)
        from ars.base.contracts.scene.repo import RULE, reference_errors
        from ars.base.project.scene_repo import AGENT_DIR
        # A pack in .agent/ (ars_robot_compose) is copied into dependencies/ on commit (bundle.import_robot).
        outside = [r for r in instances if Path(r['pack']).parts[0] != AGENT_DIR]
        progress = dict(phase='checking robot packs')
        if (run := CALL_RUN.get()) is not None:
            run['progress'] = progress.copy
        errors = await asyncio.to_thread(reference_errors, root, {'robots': outside})
        if errors:
            raise ToolError('robot pack not committable: ' + '; '.join(errors) + '. ' + RULE, 'structure')
        physics = await asyncio.to_thread(self._verified_physics, root, instances)
        from ars.base.contracts.scene.initial_state import robot_start_warnings
        warnings = await asyncio.to_thread(robot_start_warnings, root, instances)
        progress['phase'] = 'committing placement and updating the worker'
        receipt = await self._scene_fields('ars_scene_set_robots', {'robots': instances, **physics})
        modes = {r['name']: r['controller_mode'] for r in instances if r.get('controller_mode') is not None}
        return dict(receipt, **({'physics': physics} if physics else {}), **({'controller_mode': modes} if modes else {}),
                    **({'warnings': [*receipt.get('warnings', []), *warnings]} if warnings else {}))

    def _verified_physics(self, root, instances):
        """The scene solver settings the robots' physics verification fixed (composed mobile, legged or humanoid
        robots), which the scene adopts; {} when no pack carries one."""
        from ars.base.contracts.scene.config import SceneConfig
        from ars.world.robots.adapters.verified import scene_options, verified_options
        scene = self._repo().scene()
        control_hz = scene.get('control_hz', SceneConfig.control_hz)
        try:
            verified, _ = verified_options([resolve_reference(root, r['pack']) for r in instances], control_hz)
            if verified is None:
                return {}
            settings = scene_options(verified, control_hz)
        except ValueError as exc:
            raise ToolError(f'robot physics verification: {exc}', 'structure') from None
        return dict({k: settings[k] for k in ('mujoco_integrator', 'solver_iterations', 'substeps')},
                    solver_options={**(scene.get('solver_options') or {}), **settings['solver_options']})

    async def ars_scene_set_cameras(self, cameras):
        from ars.base.contracts.render.camera import CameraRig
        if isinstance(cameras, list):
            cameras = [_unit_mount(camera) for camera in cameras]
        rig = None if cameras == [] else CameraRig.from_dict(dict(schema='ars.camera-rig.v1', cameras=cameras)).to_dict()
        receipt = await self._scene_fields('ars_scene_set_cameras', {'camera_rig': rig})
        return dict(receipt, rig=rig)

    async def ars_scene_set_lighting(self, lighting):
        from ars.base.contracts.render.appearance import validate_lighting
        from ars.base.contracts.scene.repo import RULE, reference_errors, stored_reference
        if lighting is not None:
            repo = self._repo()
            try:
                environment = lighting.get('environment') if isinstance(lighting, dict) else None
                if isinstance(environment, dict) and isinstance(environment.get('hdr'), str):
                    # Stored scene-relative or as ${ARS_CATALOGUE_ROOT}/..., the two forms seal accepts.
                    path = resolve_reference(repo.root, environment['hdr'])
                    validate_lighting(dict(lighting, environment=dict(environment, hdr=str(path))))
                    stored = stored_reference(repo.root, path)
                    if Path(stored).is_absolute():
                        raise ValueError(f'environment.hdr {environment["hdr"]!r} is outside the scene repository and '
                                         'the catalogue')
                    lighting = dict(lighting, environment=dict(environment, hdr=stored))
                else:
                    validate_lighting(lighting)
            except ValueError as exc:
                raise ToolError(f'lighting: {exc}', 'structure') from None
            errors = reference_errors(repo.root, {'lighting': lighting})
            if errors:
                raise ToolError('lighting: ' + '; '.join(errors) + '. ' + RULE, 'structure')
        receipt = await self._scene_fields('ars_scene_set_lighting', {'lighting': lighting})
        return dict(receipt, lighting=lighting)

    async def ars_scene_set_look(self, object=None, look=_EVIDENCE_MISSING, files=None, looks=None):
        if looks is not None:
            if object is not None or look is not _EVIDENCE_MISSING or files is not None:
                raise ToolError('use looks or object/look/files')
            return await scene_look.set_batch(self, looks, serialize=_scene_bytes, limit=RECORD_FILE_LIMIT, part_re=PART,
                resolve_source=lambda repo, src: self._record_source(repo, src, refuse=lambda m: f'look: {m}', kind='structure'))
        if object is None or look is _EVIDENCE_MISSING:
            raise ToolError('a single look write requires object and look')
        return await scene_look.set_look(self, object, look, files, serialize=_scene_bytes, limit=RECORD_FILE_LIMIT, part_re=PART,
            resolve_source=lambda repo, src: self._record_source(repo, src, refuse=lambda m: f'look: {m}', kind='structure'))

    async def ars_scene_set_rules(self, constraints=None, rules=None, passive_forces=None, **behavior):
        fields = {} if passive_forces is None else {'passive_forces': passive_forces or None}
        if constraints is not None:fields["constraints"] = constraints
        if rules is not None:fields["rules"] = rules
        install = scene_behavior.Install(self._repo(), self._inside_agent, behavior)
        receipt = await self._scene_fields('ars_scene_set_rules', {**fields, **install.fields}, install=install)
        return dict(receipt, **install.receipt())

    async def ars_scene_set_ground(self, height, implicit=True, reason=None):
        if not implicit and not str(reason or '').strip():
            raise ToolError('implicit=false needs a reason: name the floor or support that covers every place an object '
                            'can fall', 'structure')
        return await self._scene_fields('ars_scene_set_ground', {'ground_height': height, 'implicit_ground': bool(implicit)},
                                        note=None if implicit else 'no implicit ground: ' + str(reason).strip())

    async def ars_cloth_state(self, name, sets=None, leaves=None):
        from .core import command
        state = await self.bridge.state()
        result = await self.bridge.read('command', command(state['generation'], 'cloth_state', dict(name=name, sets=sets or [], leaves=leaves or [])))
        if result.get('status') != 'APPLIED':raise ToolError('cloth_state: ' + str(result.get('error') or result.get('status')), 'world')
        return result['data']

    async def ars_scene_write_evidence(self, object, kind=None, payload=_EVIDENCE_MISSING, scope='object', entries=None, mode='replace'):
        from ars.base.contracts.validate import identifier
        from ars.base.project.scene_repo import scene_entities
        identifier(object)
        example = EVIDENCE_EXAMPLE if object == 'video' else (
            f'{{"object":"{object}","kind":"limitations","payload":["the back is occluded in every frame"]}}')
        if mode not in ('replace', 'update'):
            raise ToolError('mode must be replace or update')
        if scope not in ('object', 'scene'):
            raise ToolError(evidence_refusal(f'scope {scope!r} is not object or scene', example))
        if entries is None:
            if payload is _EVIDENCE_MISSING:
                raise ToolError(evidence_refusal('a single write needs kind and payload', example))
            entries = [dict(kind=kind, payload=payload)]
        elif kind is not None or payload is not _EVIDENCE_MISSING:
            raise ToolError(evidence_refusal('use entries or kind/payload, not both', example))
        if not isinstance(entries, list) or not entries:
            raise ToolError(evidence_refusal('entries must be a nonempty array', example))
        fields = {}
        for row in entries:
            if not isinstance(row, dict) or set(row) != {'kind', 'payload'}:
                raise ToolError(evidence_refusal('each entry needs kind and payload', example))
            name, value = row['kind'], row['payload']
            identifier(name)
            if name == 'object' or name in fields:
                raise ToolError('evidence kinds must be unique and cannot replace object identity')
            scene_look.check_evidence_not_look(object, name, value)
            if scope == 'scene' and object != 'video':
                raise ToolError(evidence_refusal(f'scope scene writes only object video (evidence/video.json), not '
                                                 f'{object!r}', EVIDENCE_EXAMPLE))
            if scope == 'scene' and name not in VIDEO_EVIDENCE_FIELDS:
                raise ToolError(evidence_refusal(f'evidence/video.json has no field {name!r}', EVIDENCE_EXAMPLE))
            # Checkers select geoms by role; a role outside the vocabulary would be stored and silently ignored.
            if scope == 'object' and name == 'parts' and (problem := part_roles_problem(value)):
                raise ToolError(problem, 'structure')
            fields[name] = value
        repo = self._repo()
        known, copies = {}, {}
        if object == 'video' and 'cameras' in fields:  # frames by frame_id, checked now (no image paths: GEN-06)
            try:raw = _scene_bytes(camera_estimates(repo.root, fields))
            except ValueError as exc:raise ToolError(evidence_refusal(f'cameras: {exc}', CAMERAS_EXAMPLE)) from None
            sha = hashlib.sha256(raw).hexdigest()
            fields['cameras'] = dict(path=f'{EVIDENCE_FILES}{sha[:16]}/cameras.json', sha256=sha)
            copies[fields['cameras']['path']] = raw

        def ignored(relative):
            if relative not in known:
                known[relative] = repo.ignored(relative)
            return known[relative]
        for name, value in fields.items():
            fields[name], more, problems = portable_evidence(repo.root, value, ignored, RECORD_FILE_LIMIT)
            if problems:
                raise ToolError(evidence_refusal(f'{name}: ' + '; '.join(problems[:3]) + '. A file the evidence names must '
                                                 'exist (it is copied in when outside the scene or in .agent/) or be a '
                                                 'scene-relative path', '{"object":"video","scope":"scene","kind":"cameras",'
                                                 '"payload":{"path":"../checks/recovered_cameras.json"}}'))
            copies.update(more)
        receipt = {}

        async def prepare(repo):
            entities = scene_entities(repo.scene())
            if scope == 'object' and object not in entities:
                hint = {'video': 'video evidence takes scope scene', 'task': 'task evidence is no scene sidecar'}.get(object)
                raise ToolError(evidence_refusal(f'unknown scene entity {object!r}' + (f' ({hint})' if hint else '')
                                                 + f'; entities: {", ".join(sorted(entities)[:12]) or "none"}', example),
                                'structure')
            if scope == 'scene' and object in entities:
                raise ToolError('scene video evidence conflicts with an entity named video', 'structure')
            path = repo.root / 'evidence' / (object + '.json')
            self._check_replay_write(path)
            side = json.loads(path.read_text(encoding='utf-8')) if path.exists() else (
                {'object': object} if scope == 'object' else {})
            if not isinstance(side, dict) or (scope == 'scene' and 'object' in side) or (
                    scope == 'object' and side.get('object') != object):
                raise ToolError('evidence sidecar identity conflicts with the requested scope', 'structure')
            removed = 0
            for name, value in fields.items():
                old = side.get(name, {})
                if mode == 'update':
                    if name != 'params' or not isinstance(value, dict) or not isinstance(old, dict):
                        raise ToolError('mode=update requires a params map', 'structure')
                    fields[name] = {**old, **value}
                elif isinstance(old, dict):
                    removed += len(old.keys() - value.keys()) if isinstance(value, dict) else len(old)
            if removed:
                receipt['removed_keys'] = removed
            side.update(fields)
            return path, _scene_bytes(side)

        def apply(repo, context):
            path, data = context

            def cited():
                names = [p.relative_to(repo.root).as_posix() for p in (repo.root / 'evidence').glob('*.json')]
                return cited_evidence(names, lambda name: (repo.root / name).read_bytes())
            before = cited()
            for relative, raw in {**copies, path.relative_to(repo.root).as_posix(): data}.items():
                (repo.root / relative).parent.mkdir(parents=True, exist_ok=True)
                (repo.root / relative).write_bytes(raw)
            # A copy no sidecar cites any more leaves in this commit (seal drops uncited copies: dependency_payload).
            for folder in before - cited():
                if (repo.root / EVIDENCE_FILES / folder).is_dir():
                    shutil.rmtree(repo.root / EVIDENCE_FILES / folder)

        result = await self._scene_write('ars_scene_write_evidence', f'Write evidence {object}',
                                       json.dumps(fields, ensure_ascii=False), prepare, apply,
                                       f'ars: evidence {object} ' + ','.join(fields), unchanged_ok=True)
        hashes = {name: hashlib.sha256(_scene_bytes(value)).hexdigest() for name, value in fields.items()}
        receipt.update(status=result['status'], commit=result['commit'], evidence={name: dict(sha256_prefix=hashes[name][:12],
                       count=len(value) if isinstance(value, (list, dict)) else 1) for name, value in fields.items()})
        if len(json.dumps(receipt, separators=(',', ':'), ensure_ascii=False)) > RECEIPT_CHARS:
            receipt['evidence'] = dict(kinds=len(fields), sha256_prefix=hashlib.sha256(_scene_bytes(hashes)).hexdigest()[:12])
        if copies:
            receipt['copied'] = len(copies)

        if 'GEN-07' in result and result['GEN-07']['verdict'] == 'fail':
            receipt['GEN-07'] = result['GEN-07']
        record = CALL_RECORD.get()
        if record is not None:
            record['receipts'].append(dict(evidence={name: dict(sha256=hashes[name], count=receipt['evidence'][name]['count']
                                                                if name in receipt['evidence'] else None)
                                                     for name in fields}))
        return receipt

    async def ars_scene_add_object(self, name=None, spec=None, position=None, quaternion=None, objects=None, replace=False, settle=True):
        if objects is None:
            objects = [dict(name=name, spec=spec, position=position, quaternion=quaternion)]
        elif not objects or any(v is not None for v in (name, spec, position, quaternion)):
            raise ToolError('give objects or a single object')
        objects, rows, details = strip_settle_specs(objects, settle)
        names = [row['name'] for row in rows]
        if len(set(names)) != len(names):
            raise ToolError('duplicate object name')
        # Bad input is refused now, not after the line's other writes and the build and GPU slots (T31: 113-326 s).
        found = await asyncio.gather(*(self._preflight(self._repo(), row['name'], row['spec'], contract=True)
                                       for row in objects), return_exceptions=True)
        if failed := next((e for e in found if isinstance(e, BaseException) and not isinstance(e, Exception)), None):
            raise failed  # a cancellation is not a refusal
        if name is not None and isinstance(found[0], Exception):
            raise found[0]
        if errors := [f'{n}: {error}' for n, error in zip(names, found) if isinstance(error, Exception)]:
            raise ToolError('\n'.join(errors), 'structure')
        library = {}

        def entities_free(repo):
            from ars.base.project.scene_repo import scene_entities
            scene = repo.scene()
            entities = scene_entities(scene)
            owned = scene_objects.plan_removals(repo, scene, [n for n in names if n in entities]) if replace else []
            for n in names:
                if not replace and n in entities:
                    raise ToolError(f'the scene already has an entity named {n!r}')
                for relative in (n, f'packs/{n}', f'evidence/{n}.json', f'evidence/look/{n}.json'):
                    if relative not in owned and (repo.root / relative).exists():
                        raise ToolError(f'{relative} already exists in the scene repository')
            return scene, owned

        # The builds run before the scene gate and the line lock, held only for the commit (L2b: a 416 s add held its
        # line's writes); a fitted collision not ready within FIT_WAIT_S lands later (collision_jobs).
        repo = self._repo()
        with suppress(OSError, json.JSONDecodeError):  # refused before any build; checked again under the lock
            await asyncio.to_thread(entities_free, repo)
        builds, fits = await self.object_builds(repo, objects, found, single=name is not None)

        async def prepare(repo):
            return (*entities_free(repo), builds)

        settled_out = {}

        def apply(repo, context):
            from ars.world.assets.build.pack import scene_files
            scene, owned, builds = context
            scene_objects.delete_files(repo, owned)
            inputs = {}
            for row, (out, result, hashes) in zip(rows, builds):
                inputs.update(hashes)
                if result.get('library'):
                    library[row['name']] = result['library']
                for relative in scene_files(result):
                    target = repo.root / relative
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(out / relative, target)
                scene.setdefault(COLLECTION, []).append(dict(name=row['name'], pack=result['pack'], pack_sha256=result['pack_sha256'],
                                                             source_root='.', position=row['position'], quaternion=row['quaternion']))
            self._write_scene(repo, scene)
            settled_out.update(settle_added(repo, scene, COLLECTION, rows, builds, self._write_scene))
            return {'inputs': inputs}

        label = ', '.join(names)
        detail = json.dumps(dict(objects=details, replace=replace) if name is None or replace else details[0], ensure_ascii=False)
        title = f'Add object {name} → {rounded(position, 3)}' if name else f'Add object {label}'
        # tools.calls.GATE_IN_TOOL: this call takes the scene gate itself, after its builds (a line has no gate).
        async with (nullcontext() if on_line() else self.scene_gate().exclusive()):
            written = await self._scene_write('ars_scene_add_object', title, detail, prepare, apply, f'ars: add object {label}', checked='asset contract')
            # Landed (not refused/unchanged/reverted): earlier fits stop before a fit commit can take the gate or line lock.
            self.fits_supersede(repo, names)
            receipt = await self._with_overrides(written, *names)
        extra = {**({FIT_FIELD: pending} if (pending := self.fits_start(repo, fits)) else {}),
                 **({'settled': settled_out} if settled_out else {}),
                 **({'library': library[name] if name else library} if library else {})}
        return {**receipt, **extra} if extra else receipt

    ars_scene_drop = drop

    ars_scene_move_object = move

    async def ars_scene_remove_object(self, name=None, names=None):
        if names is None:
            names = [name] if name else []
        elif name is not None:
            raise ToolError('give name or names, not both')
        if not names:
            raise ToolError('give name or a nonempty names list')

        async def prepare(repo):
            scene = repo.scene()
            return scene, scene_objects.plan_removals(repo, scene, names)

        def apply(repo, context):
            scene, owned = context
            self._write_scene(repo, scene)
            scene_objects.delete_files(repo, owned)

        label = ', '.join(names)
        detail = json.dumps(dict(name=name) if name else dict(names=names), ensure_ascii=False)
        return await self._scene_write('ars_scene_remove_object', f'Delete object {label}', detail,
                                       prepare, apply, f'ars: remove object {label}', checked='object exists')

    async def ars_scene_set_params(self, name, params):
        if not isinstance(params, dict) or not params or len(params) > 64:
            raise ToolError('params must map 1..64 "<element>.<attr>" keys to MJCF attribute strings')
        for key, value in params.items():
            parts = key.split('.')
            if len(parts) == 2 and parts[1] == 'initial' or key == 'restitution':  # object restitution "0".."1"
                float(value)
                continue
            if not (len(parts) == 2 or len(parts) == 3 and parts[1] == 'inertial') or parts[-1] not in PARAM_ATTRS \
                    or not isinstance(value, str) or len(value) > 200:
                raise ToolError(f'bad param {key!r}: use "<element>.<attr>" or "<body>.inertial.<attr>" with attr in {PARAM_ATTRS}')
        initial = {k[:-8]: float(v) for k, v in params.items() if k.endswith('.initial')}
        attributes = {k: v for k, v in params.items() if not k.endswith('.initial') and k != 'restitution'}

        def edited(repo, item):
            import xml.etree.ElementTree as ET
            manifest = json.loads((repo.root / item['pack']).read_text(encoding='utf-8'))
            entry = manifest['entry']
            if item.get('source_root') not in ('.', './', ''):
                raise ToolError('set_params edits objects whose model lives in the scene repository (source_root ".")')
            path = repo.root / entry
            tree = ET.parse(path, ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))
            elements = {e.get('name'): e for e in tree.getroot().iter() if e.tag in ('body', 'geom', 'joint', 'site') and e.get('name')}
            before = {}
            for key, value in attributes.items():
                parts = key.split('.')
                element = elements.get(parts[0])
                if element is None or (len(parts) == 3 and element.tag != 'body'):
                    raise ToolError(f'{key}: no named element {parts[0]!r} in {entry}', 'structure')
                if len(parts) == 3:
                    inertial = element.find('inertial')
                    if inertial is None:
                        raise ToolError(f'{key}: body {parts[0]} has no <inertial>', 'structure')
                    element = inertial
                before[key] = element.get(parts[-1])
                element.set(parts[-1], value)
            return entry, ET.tostring(tree.getroot(), encoding='unicode').encode('utf-8') + b'\n', before

        def sidecar(repo, data):
            for path in sorted((repo.root / 'evidence').glob('*.json')):
                try:
                    side = json.loads(path.read_text(encoding='utf-8'))
                except ValueError:
                    continue
                if isinstance(side, dict) and side.get('object') == name and isinstance(side.get('params'), dict):
                    for key, value in attributes.items():
                        side['params'][key] = {**(side['params'].get(key) or {}), 'level': 'assumed', 'value': value,
                                               'note': 'set by the editor agent (build mode)'}
                    data[path.relative_to(repo.root).as_posix()] = (json.dumps(side, indent=2, sort_keys=True) + '\n').encode()
            return data

        async def prepare(repo):
            _, item = self._object(repo, name)
            entry, text, before = edited(repo, item)
            # Check the edited model in a scene-shaped copy under .agent/ before asking.
            work = self._agent_dir(repo) / BUILD_DIR / f'params-{uuid.uuid4().hex[:12]}'
            model = Path(entry).parts[0]
            shutil.copytree(repo.root / model, work / model)
            pack = Path(item['pack'])
            shutil.copytree(repo.root / pack.parent, work / pack.parent)
            (work / entry).write_bytes(text)
            try:
                result = await self._assets('check', work, entry, '--pack', pack.as_posix(), '--load',
                                            *(['--initial-joints', json.dumps(initial)] if initial else []))
            finally:
                shutil.rmtree(work, ignore_errors=True)
            if not result.get('ok'):
                raise ToolError(json.dumps(dict(error='the edited object does not pass the asset contract', **self._check_summary(result)),
                                           ensure_ascii=False)[:6000])
            return entry, text, before, result.get('initial_joints')

        def apply(repo, context):
            entry, text, _, normalized = context
            if attributes:(repo.root / entry).write_bytes(text)
            if initial or 'restitution' in params:
                scene, item = self._object(repo, name)
                values = {k: v for k, v in item.get('initial_joints', {}).items() if k not in initial}
                values.update(normalized or {})
                if values:item['initial_joints'] = values
                else:item.pop('initial_joints', None)
                if 'restitution' in params:item['restitution'] = float(params['restitution'])
                self._write_scene(repo, scene)
            for relative, data in sidecar(repo, {}).items():
                (repo.root / relative).write_bytes(data)

        detail = json.dumps(params, ensure_ascii=False)
        return await self._with_overrides(await self._scene_write(
            'ars_scene_set_params', f'Change parameters {name}: {len(params)} items', detail, prepare, apply,
            f'ars: set {len(params)} parameter(s) of {name}', checked='asset contract, object load'), name)
