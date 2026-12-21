# SPDX-License-Identifier: Apache-2.0
"""Engine-free host channels and display composition."""
from collections.abc import Mapping
from dataclasses import dataclass
import enum
from types import MappingProxyType
from typing import NamedTuple


class ChannelKind(enum.StrEnum):
    STATIC='static'
    SAMPLE='sample'
    EVENT='event'


class Rate(enum.StrEnum):
    GENERATION='generation'
    PUBLISH='publish'
    STEP='step'
    ON_CHANGE='on_change'
    QUERY='query'


@dataclass(frozen=True)
class FieldSpec:
    dtype: str
    shape: str
    tag: str


@dataclass(frozen=True)
class ChannelSpec:
    name: str
    version: int
    kind: ChannelKind
    rate: Rate
    devices: frozenset
    fields: Mapping[str, FieldSpec]
    worlds: bool


class Health(NamedTuple):
    valid: bool
    stale: bool
    fault: object


class SampleHeader(NamedTuple):
    channel: str
    version: int
    seq: int
    generation: int
    world_generations: tuple
    step: int
    time_s: float | None
    epoch: int
    health: Health
    produced_ns: int


class Sample(NamedTuple):
    header: SampleHeader
    payload: Mapping


class Need(NamedTuple):
    channel: str
    versions: range
    fields: frozenset | None = None
    device: str = 'host'
    mode: str = 'latest'


class Grant(NamedTuple):
    channel: str
    version: int
    device: str
    mode: str


class Refusal(NamedTuple):
    channel: str
    code: str
    detail: str


class Frame(NamedTuple):
    seq: int
    samples: Mapping


HOST_CHANNELS = (
    ChannelSpec('state.identity',1,ChannelKind.SAMPLE,Rate.PUBLISH,frozenset({'host'}),MappingProxyType({
        'schema':FieldSpec('json','','meta'), 'world_id':FieldSpec('i32','','meta'),
        'world_count':FieldSpec('i32','','structure'), 'config_sha256':FieldSpec('json','','structure'),
        'worker_session_id':FieldSpec('json','','meta'), 'articulations':FieldSpec('json','','structure')}),False),
    ChannelSpec('state.poses',1,ChannelKind.SAMPLE,Rate.PUBLISH,frozenset({'host'}),MappingProxyType({
        'body_names':FieldSpec('json','B','structure'), 'body_q':FieldSpec('f32','W*B,7','world'),
        'surface_state':FieldSpec('json','','world'), 'surface_canvas':FieldSpec('json','','world'), 'rod_spans':FieldSpec('json','S','structure')}),True),
    ChannelSpec('state.velocities',1,ChannelKind.SAMPLE,Rate.PUBLISH,frozenset({'host'}),MappingProxyType({
        'body_qd':FieldSpec('f32','W*B,6','world')}),True),
    ChannelSpec('state.joints',1,ChannelKind.SAMPLE,Rate.PUBLISH,frozenset({'host'}),MappingProxyType({
        'joint_q':FieldSpec('f32','D','world'), 'joint_qd':FieldSpec('f32','D','world'),
        'effectors':FieldSpec('json','E','world')}),True),
    ChannelSpec('state.robot',1,ChannelKind.SAMPLE,Rate.PUBLISH,frozenset({'host'}),MappingProxyType({
        'solver':FieldSpec('json','','structure'), 'model_robots':FieldSpec('json','R','world'),
        'tcp_goals':FieldSpec('json','','world')}),False),
    ChannelSpec('state.cameras',1,ChannelKind.SAMPLE,Rate.PUBLISH,frozenset({'host'}),MappingProxyType({
        'camera_poses':FieldSpec('json','C','world')}),False),
    ChannelSpec('state.particles',1,ChannelKind.SAMPLE,Rate.PUBLISH,frozenset({'host'}),MappingProxyType({
        'particle_q':FieldSpec('f32','N,3','world'), 'particle_qd':FieldSpec('f32','N,3','world'),
        'particle_regions':FieldSpec('json','','world'), 'particle_loads':FieldSpec('json','','world'), 'surface_fluids':FieldSpec('json','','world'), 'particle_flags':FieldSpec('i32','N','world'), 'particle_sinks':FieldSpec('json','','world'),
        'particle_spans':FieldSpec('json','S','structure'), 'particle_sets':FieldSpec('json','','structure')}),True),
    ChannelSpec('state.interaction',1,ChannelKind.SAMPLE,Rate.ON_CHANGE,frozenset({'host'}),MappingProxyType({
        'particle_boundaries':FieldSpec('json','','world'), 'static_poses':FieldSpec('json','','world'),
        'rigid_drags':FieldSpec('json','','world'), 'body_drag':FieldSpec('json','','world')}),False),
    ChannelSpec('session.playback',1,ChannelKind.EVENT,Rate.ON_CHANGE,frozenset({'host'}),MappingProxyType({
        'playback':FieldSpec('json','','meta'), 'paced_step':FieldSpec('json','','meta'), 'history_version':FieldSpec('i32','','history'),
        'environment_version':FieldSpec('i32','','meta'), 'checkpoints':FieldSpec('json','','structure')}),False),
    ChannelSpec('state.health',1,ChannelKind.SAMPLE,Rate.PUBLISH,frozenset({'host'}),MappingProxyType({
        'run_health':FieldSpec('json','','world'), 'free_root_bodies':FieldSpec('json','','structure'), 'effect_health':FieldSpec('json','','world')}),False),
    ChannelSpec('session.health',1,ChannelKind.EVENT,Rate.ON_CHANGE,frozenset({'host'}),MappingProxyType({
        'health':FieldSpec('json','','meta')}),False),
)
HEADER_KEYS = ('generation','step','time_s')
DISPLAY_LAYOUT = (
    ('schema','state.identity'), ('world_id','state.identity'), ('world_count','state.identity'),
    ('generation',None), ('step',None), ('time_s',None), ('config_sha256','state.identity'),
    ('body_names','state.poses'), ('body_q','state.poses'), ('body_qd','state.velocities'), ('run_health','state.health'), ('free_root_bodies','state.health'), ('effect_health','state.health'),
    ('joint_q','state.joints'), ('joint_qd','state.joints'), ('effectors','state.joints'),
    ('solver','state.robot'), ('model_robots','state.robot'), ('rod_spans','state.poses'),
    ('particle_q','state.particles'), ('particle_qd','state.particles'), ('particle_spans','state.particles'),
    ('particle_regions','state.particles'), ('particle_loads','state.particles'), ('surface_fluids','state.particles'), ('particle_flags','state.particles'), ('particle_sinks','state.particles'), ('surface_state','state.poses'), ('surface_canvas','state.poses'), ('particle_sets','state.particles'), ('worker_session_id','state.identity'), ('playback','session.playback'), ('tcp_goals','state.robot'), ('particle_boundaries','state.interaction'),
    ('history_version','session.playback'), ('environment_version','session.playback'),
    ('checkpoints','session.playback'), ('static_poses','state.interaction'), ('rigid_drags','state.interaction'),
    ('paced_step','session.playback'), ('articulations','state.identity'),
    ('body_drag','state.interaction'), ('health','session.health'), ('camera_poses','state.cameras'),
)


def display_tags() -> dict:
    fields={key:field.tag for spec in HOST_CHANNELS for key,field in spec.fields.items()}
    return {key:'meta' if channel is None else fields[key] for key,channel in DISPLAY_LAYOUT}


def split_display(sample, *, seq, produced_ns) -> dict[str, Sample]:
    layout=dict(DISPLAY_LAYOUT)
    for key in sample:
        if key not in layout and key not in HEADER_KEYS:
            raise ValueError(f'display key {key!r} has no bus channel (base/contracts/protocol/bus.py DISPLAY_LAYOUT)')
    health=Health(**sample['health']) if 'health' in sample else Health(True,False,None)
    result={}
    for spec in HOST_CHANNELS:
        payload={key:sample[key] for key,channel in DISPLAY_LAYOUT if channel==spec.name and key in sample}
        if payload:
            header=SampleHeader(spec.name,spec.version,seq,sample['generation'],(sample['generation'],),
                                sample['step'],sample.get('time_s'),0,health,produced_ns)
            result[spec.name]=Sample(header,payload)
    return result


def compose_visual_state(samples) -> dict:
    header=next(iter(samples.values())).header
    if any((s.header.seq,s.header.generation,s.header.step)!=(header.seq,header.generation,header.step)
           for s in samples.values()):
        raise ValueError('samples from different publishes')
    result={}
    for key,channel in DISPLAY_LAYOUT:
        if channel is None:
            value=getattr(header,key)
            if key!='time_s' or value is not None:result[key]=value
        elif channel in samples and key in samples[channel].payload:
            result[key]=samples[channel].payload[key]
    return result
