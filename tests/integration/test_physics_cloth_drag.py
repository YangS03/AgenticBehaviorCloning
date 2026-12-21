"""Closed 2F-85 pads drag cloth by contact, with no particle bindings."""
import json
import unittest
from ars.base.records.artifacts import RunContext
from ars.world.physics.probes.cloth.resolution import cloth_pad_report
from ars.app.runtime.observe.cloth_state import cloth_state
from ars.app.runtime.reload.scene_reload import validate_candidate
from _physics_cloth import measure
from _physics_cloth import TABLE, failures, run


class ClothDrag(unittest.TestCase):
    def test_drag(self):
        self.assertEqual(failures('drag',run('drag')),[])

    def test_collision_pad_preflight_and_owner_reading(self):
        context = RunContext.create(task_id='cloth-preflight',candidate_commit='0'*40)
        raw,_ = measure.panda_scene(context.temporary,context.cache)
        raw['cloths'][0]['sets']=[dict(name='corner',indices=[0])]
        execution = measure.compile_at(context.temporary,raw,'cpu',context.cache)
        try:
            pads = cloth_pad_report(execution)
            self.assertEqual({p['finger'].split('/')[-1] for p in pads},{'gripper__left_pad','gripper__right_pad'})
            self.assertAlmostEqual(min(p['pad_half_width_m'] for p in pads),.009375)
            execution.step()
            reading = cloth_state(execution,'towel',['corner'],[dict(kind='particle_set_axis',subject='towel/all',index=2,stat='mean',lower=0.,upper=1.)])
            self.assertAlmostEqual(reading['leaves'][0]['value'],reading['centroid'][2])
            self.assertEqual(reading['sets']['corner'],execution.snapshot()['particle_q'][0])
            self.assertEqual(reading['step'],1)
            self.assertTrue(reading['contacts'])
        finally:execution.close()
        raw['cloths'][0]['cells']=[3,3]
        candidate = context.temporary/'coarse.json'; candidate.write_text(json.dumps(raw),encoding='utf-8')
        with self.assertRaisesRegex(ValueError,'smallest finger-pad half-width'):
            validate_candidate(candidate,context.cache,cloth_report=True)

    def test_yam_pad_with_spherical_surface_details(self):
        context = RunContext.create(task_id='yam-cloth-preflight',candidate_commit='0'*40)
        manifest = measure.ROOT/'content/robots/arms/yam/manifest.json'
        robot = dict(name='yam',pack=str(manifest),pack_sha256=measure.digest(manifest),
                     source_root=str(measure.ROOT/'third_party/mujoco_menagerie'))
        raw = measure.scene([], [measure.cloth([0,0,1], [.01,.01], [2,2])])
        raw['robots'] = [robot]
        execution = measure.compile_at(context.temporary,raw,'cpu',context.cache)
        try:
            pads = cloth_pad_report(execution)
            self.assertEqual({p['finger'].split('/')[-1] for p in pads}, {'lf_down', 'rf_down'})
            for pad in pads:
                self.assertAlmostEqual(pad['pad_half_width_m'], .006)
        finally:execution.close()

    def test_table_and_weak_configuration(self):
        table = json.loads(TABLE.read_text(encoding='utf-8'))
        for row in table['metrics']:
            self.assertTrue({'scenario','metric','unit','kind','threshold','measured','margin','rationale'}<=row.keys())
            self.assertEqual(set(row['measured']),{'cpu','cuda'})
        weak = table['weak_configuration']
        values = run(weak['scenario'],weak=weak['name'])
        follow = next(r for r in table['metrics'] if r['scenario']=='drag' and r['metric']=='follow_error_m')
        self.assertGreater(values['follow_error_m'],follow['threshold'],values)
