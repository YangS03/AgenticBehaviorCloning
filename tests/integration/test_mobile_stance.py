"""Free-root stance and attached-arm checks using Spot and H1 geometry."""
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from uuid import uuid4
import xml.etree.ElementTree as ET

import mujoco


from ars.base.records.artifacts import RunContext
from ars.world.assets.sources import digest
from ars.base.contracts.scene.config import SceneConfig
from ars.world.robots.library.authoring import publish
from ars.world.robots.parts.compose import compose_tree
from ars.world.robots.parts.faces import geom_points
from ars.app.runtime.session.commands import CommandService
from ars.world.scene.compiler import compile_scene

REPO = Path(__file__).resolve().parents[2]
MODELS = REPO/'third_party/mujoco_menagerie'


def stand_key(model, name):
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key(name).id)
    mujoco.mj_forward(model, data)
    return data


def support_fixture(work, name):
    pack = work/name
    folder = pack/name
    if name == 'spot':
        src = MODELS/'boston_dynamics_spot/spot.xml'
        xml = ET.parse(src)
        shutil.copytree(src.parent/'assets', folder/'assets')
        trunk = xml.find('worldbody/body')
        body = trunk.get('name')
        semantics = dict(home=xml.find('keyframe/key').get('name'),
                         joint_groups=dict(legs=[j.get('name') for j in trunk.iter('joint')]))
        category = 'support.legged'
    else:
        original = REPO/'content/robots/humanoids/unitree-h1-inspire'
        src = original/'unitree-h1-inspire/model.xml'
        xml = ET.parse(src)
        shutil.copytree(src.parent/'meshes', folder/'meshes')
        semantics = json.loads((original/'semantics.json').read_bytes())
        model = mujoco.MjModel.from_xml_path(str(src))
        data = stand_key(model, semantics['home'])
        lowest = []
        for i, box in enumerate(model.geom_aabb):
            if model.geom_contype[i] or model.geom_conaffinity[i]:
                vertical = data.geom_xmat[i].reshape(3,3)[2]
                lowest.append(data.geom_xpos[i,2] + vertical@box[:3] - abs(vertical)@box[3:])
        height = -min(lowest)
        trunk = xml.find('worldbody/body')
        trunk.insert(0, ET.Element('freejoint', name='floating_trunk'))
        trunk.set('pos',f'0 0 {height}')
        for key in xml.findall('keyframe/key'):
            key.set('qpos',f'0 0 {height} 1 0 0 0 '+key.get('qpos'))
            if key.get('qvel'):key.set('qvel','0 0 0 0 0 0 '+key.get('qvel'))
        # A free H1 falls in about 3 s with any published gains (hip, knee and ankle in series are softer than m g h);
        # on the robot a balance controller holds it. Stiff legs stand in for that controller. The gravity compensation
        # of the arms belongs to the pack's fixed pelvis: on a free root it would carry their weight from outside.
        for servo in xml.find('actuator'):
            if any(part in servo.get('joint') for part in ('hip', 'knee', 'ankle')):
                servo.set('kp', '2000')
                servo.set('kv', '60')
        for link in xml.iter('body'):
            link.attrib.pop('gravcomp', None)
        body, category = 'torso_link', 'support.humanoid'
    semantics['base'] = dict(kind='physics', modes=['physics'])
    publish(pack, name, xml.getroot(), semantics, dict(schema='ars.robot-provenance.v1'))
    model = mujoco.MjModel.from_xml_path(str(folder/'model.xml'))
    data = stand_key(model, semantics['home'])
    trunk = model.body(body).id
    points = (geom_points(model,data,trunk)-data.xpos[trunk])@data.xmat[trunk].reshape(3,3)
    part = json.loads((REPO/'content/robots/mobile_bases/stanford-tidybot-plus-plus/part.json').read_bytes())
    part.update(pack=name,tags={'ars:class':category},base=semantics['base'],
                properties=dict(payload_kg=dict(value=2.,source='2 kg test mount rating',level='designed'),
                           verified_timestep_s=dict(value=1/600,level='measured',
                                                    source='test fixture: the 6-substep step its MJCF 2 ms snapped to')))
    part.pop('exposes',None)
    mount = part['ports'][0]
    mount['frame'] = dict(body=body,position=[0,0,float(points[:,2].max())+1e-6])
    mount.pop('load',None)
    part['ports'] = [mount]
    (pack/'part.json').write_text(json.dumps(part),encoding='utf8')
    return pack


class MobileStanceTests(unittest.TestCase):
    def test_standing_supports_with_mounted_arm(self):
        for name in ('spot','h1'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                work = Path(tmp)
                support = support_fixture(work,name)
                root = dict(instance='chassis',part=dict(pack=str(support)))
                edge = dict(parent='chassis',port='top_plate',child_port='base',
                            child=dict(instance='arm',part=dict(pack='content/robots/arms/so101')))
                spec = dict(schema='ars.robot-composition.v1',name=name+'-arm',root=root,edges=[edge])
                assembly = work/(name+'-arm')
                refusal, severity = dict(spot=('arm.hold', 'blocking'), h1=('so101.so101.grasp', 'record'))[name]
                with self.assertRaisesRegex(ValueError, refusal):
                    compose_tree(spec,assembly,repo=REPO,source_root=MODELS,cache_root=work/'cache')
                result = json.loads((assembly/'provenance.json').read_bytes())
                hold = next(row for row in result['physics_verification']['checks'] if row['check'] == 'arm.hold')
                self.assertFalse(hold['passed'])
                self.assertEqual(hold['severity'], severity)
                self.assertGreater(hold['measurements']['home']['displacement_m'], .001)
                self.assertLess(hold['measurements']['home']['rotation_deg'], 10.)  # it sways, it does not fall
                self.assertEqual(any(line.startswith('arm.hold:') for line in result['physics_verification']['records']), severity == 'record')
                payload, = [r for r in result['tree_load'] if r['check']=='payload.chassis']
                self.assertGreater(payload['margin'],0.)
                checks = {r['check']:r for r in result['support_checks']}
                for posture in ('home','stretched'):
                    for site in ('trunk','arm'):
                        row = checks[f'stance_hold.{posture}.{site}']
                        self.assertTrue(row['passed'],row)
                        self.assertLessEqual(row['value'],.001)
                self.assertFalse((assembly/'manifest.json').exists())
                pack = support/'manifest.json'
                config = SceneConfig.from_dict(dict(schema_version=1,bodies=[],solver='mujoco',model_robots=[
                    dict(name=name,pack=str(pack),source_root=str(support),pack_sha256=digest(pack),base='physics')]))
                ctx = RunContext.create(task_id='stance',candidate_commit='0'*40,root=work/'data',cache=work/'cache')
                execution = compile_scene(config,device='cpu',use_cuda_graph=False,cache=ctx.cache)
                service = CommandService(execution,ctx)
                try:
                    result = service.execute(dict(schema='ars.command.v1',request_id=uuid4().hex,generation=execution.generation,
                        name='base_move',payload=dict(instance=name,target=dict(x=.1,y=0.,yaw_deg=0.))))
                    self.assertEqual(result['data']['status'],'unsupported',result)
                    self.assertEqual(result['data']['sample_range'],[0,0])
                finally:
                    service.close()
                    execution.close()
