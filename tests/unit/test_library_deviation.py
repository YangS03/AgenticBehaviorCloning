import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools/asset_library'))
from retrieve import search


class RetrievalTests(unittest.TestCase):
    def test_deviation_order_exclusion_and_limit(self):
        base=dict(name='cabinet',category_path=['Storage'],tags=[],joints=[],articulated=False,
                  source='pilot',license='CC0',gated=False,outputs={'mjcf':'asset/model.xml'})
        witness=dict(blocking_body='part1',direction='collision_to_visual',feature='thin panel or shell',
                     witness_part_m=[.1,.2,.3])
        far=dict(base,status='deviation',worst_col02_mm=8.,**witness)
        near=dict(far,worst_col02_mm=5.2)
        good=dict(base,status='qualified',worst_col02_mm=4.)
        ac05=dict(base,status='failed',error='AC-05')
        found=search([far,ac05,near,good],'cabinet',{})
        self.assertEqual([r['worst_col02_mm'] for r in found],[4.,5.2,8.])
        self.assertEqual(found[1]['qualification'],'deviation')
        self.assertEqual({k:found[1][k] for k in witness},witness)
        self.assertEqual(search([far,near,good],'',{'max_col02_mm':6})[1]['worst_col02_mm'],5.2)
        self.assertEqual(len(search([far,near,good],'',{'max_col02_mm':6})),2)

    def test_product_words_required_when_color_is_present(self):
        base = dict(category_path=[], tags=[], joints=[], articulated=False, source='fixture',
                    license='CC0', gated=False, outputs={}, status='qualified')
        block, basin, bucket = [dict(base, name=n) for n in ('red block', 'red basin', 'bucket')]
        query = 'red basin bucket'
        self.assertEqual(search([block], query, {}), [])
        results = search([block, bucket, basin], query, {})
        self.assertEqual([r['name'] for r in results], ['red basin', 'bucket'])
        self.assertEqual(results[1]['unmatched_attributes'], ['red'])
