"""A robot pack's cited playtest config (playtest.json): every physical parameter carries a source."""
import json
from pathlib import Path


def quantity(field):
    if not field['source'].strip():
        raise ValueError('physical parameters require a source')
    return field['value']


def read_config(path):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    if 'physics_step' in config:
        from ars.base.contracts.scene.solver import PhysicsStep
        PhysicsStep.from_dict(config['physics_step'])
    quantity(config['rated_payload_kg'])
    keys = ('contact_radius_m',) if config['gripper'].get('kind') == 'suction' else ('stroke_m', 'open', 'closed')
    if config['gripper'].get('kind') == 'hand':
        keys = ()
    for key in keys:
        quantity(config['gripper'][key])
    for obj in config['grasp_objects']:
        for key in ('size_m', 'mass_kg'):
            quantity(obj[key])
    if 'static_sag' in config:
        quantity(config['static_sag']['points'])
        quantity(config['static_sag']['tolerance'])
    return config
