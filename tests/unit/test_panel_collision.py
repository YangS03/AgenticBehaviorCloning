"""Measured slabs must preserve the cavity and shelf of a rotated open box."""
from pathlib import Path
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'tools/asset_library'))
from panels import fit_slabs
from process import col02_limit, measure_coverage


class PanelCollisionTests(unittest.TestCase):
    def test_open_box_with_shelf(self):
        parts = []
        for size, pos in [
            ((.004,.12,.14),(-.082,0,0)), ((.004,.12,.14),(.082,0,0)),
            ((.16,.004,.14),(0,.062,0)), ((.16,.12,.004),(0,0,-.068)),
            ((.16,.112,.004),(0,0,.005)),
        ]:
            part = trimesh.creation.box(size)
            part.apply_translation(pos)
            parts.append(part)
        visual = trimesh.util.concatenate(parts)
        visual.apply_transform(trimesh.transformations.rotation_matrix(.37,[1,2,3]))
        pieces, _, _ = fit_slabs(visual, 5)
        self.assertEqual(len(pieces), 5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            xml = ET.Element('mujoco')
            assets = ET.SubElement(xml,'asset')
            body = ET.SubElement(ET.SubElement(xml,'worldbody'),'body',name='shelf')
            for index, mesh in enumerate([visual,*pieces]):
                name = f'm{index}'
                mesh.export(path/(name+'.obj'))
                ET.SubElement(assets,'mesh',name=name,file=name+'.obj')
                attrs = dict(group='3') if index else dict(group='2',contype='0',conaffinity='0')
                ET.SubElement(body,'geom',type='mesh',mesh=name,**attrs)
            entry = path/'model.xml'
            ET.ElementTree(xml).write(entry)
            result = measure_coverage(entry, col02_limit(visual.bounds))['shelf']
            self.assertLessEqual(result['deviation_m'], .005)
            self.assertEqual(result['pieces'], 5)

    def test_curved_part_defers_to_other_strategies(self):
        self.assertEqual(fit_slabs(trimesh.creation.icosphere(subdivisions=2), 64)[0], [])
