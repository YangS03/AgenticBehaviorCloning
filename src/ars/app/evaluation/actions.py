"""Small explicit deterministic fixtures, not a policy framework."""
from dataclasses import dataclass
from typing import Protocol
from ars.base.contracts.validate import number, object_fields, reject_graph


@dataclass(frozen=True)
class Action:
    commands: tuple=()
    stop_reason: str=""


class ActionProvider(Protocol):
    def act(self,observation:dict)->Action:...


@dataclass(frozen=True)
class ConstantAction:
    commands: tuple
    def act(self,observation):
        return Action(self.commands)


def make_provider(spec,scene):
    reject_graph(spec)
    object_fields(spec,{'kind','targets'},'action provider')
    kind=spec.get('kind')
    if kind not in {'idle','constant'}:raise ValueError('explicit idle or constant provider required; dotted factories are unsupported')
    targets=spec.get('targets',{})
    if not isinstance(targets,dict) or (kind=='idle' and targets) or (kind=='constant' and not targets):raise ValueError('invalid provider targets')
    commands=[]
    for key,values in targets.items():
        robot=next((r for r in scene.robots if r.effector_id==key),None)
        if robot is None or not isinstance(values,list) or len(values)!=len(robot.definition.joints):raise ValueError('unknown effector or target width')
        values=tuple(number(v,'target') for v in values)
        if any(not j.lower<=v<=j.upper for j,v in zip(robot.definition.joints,values,strict=True)):raise ValueError('target exceeds limits')
        commands.append((key,values))
    return ConstantAction(tuple(commands))
