"""Cylinder fixture; free lid held above a fixed jar by an axial pair."""
import math
from unittest.mock import patch
import ex_s1_fixtures as fx

XML = """<mujoco model="twist_fixture"><compiler angle="radian"/>
<worldbody><body name="jar" pos="0 0 0.1"><geom type="cylinder" size="0.06 0.1" mass="1"/></body>
<body name="lid" pos="0 0 0.35"><freejoint name="twist"/><geom type="cylinder" size="0.06 0.01" mass="0.1"/></body>
</worldbody></mujoco>"""


def build(root, *, rules=True):
    with patch.dict(fx.MODELS, {'twist_fixture/model.xml':XML}), patch.dict(fx.PACKS, {'twist-fixture':('twist_fixture/model.xml',{})}):
        fixture = fx.build(root)
    return fx.scene(objects=[fx.instance(fixture,'twist-fixture','vessel')],
        constraints=[dict(id='axis',joint='vessel/twist',parent='vessel/jar',anchor=[0,0,.25])],
        rules=[dict(id='open',when=dict(joint='vessel/twist',gte=4*math.pi),then=dict(release='axis'))] if rules else [])
