import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import mujoco

from ars.world.assets.build.blender import BlenderError, executable
from ars.world.assets.sources import digest
from ars.world.robots.library.authoring import import_urdf


ROOT = Path(__file__).resolve().parents[2]


class ColladaMaterialTest(unittest.TestCase):
    def test_two_materials_on_one_geometry(self):
        try:
            blender = executable()
        except BlenderError as exc:
            self.skipTest(str(exc))
        effects = []
        materials = []
        bindings = []
        triangles = []
        groups = {'red': ('1 0 0', '0 2 1'), 'blue': ('0 0 1', '1 2 3 0 3 2 0 1 3')}
        for name, (rgb, indices) in groups.items():
            effects.append(f'<effect id="{name}fx"><profile_COMMON><technique sid="t"><lambert>'
                           f'<diffuse><color>{rgb} 1</color></diffuse></lambert></technique></profile_COMMON></effect>')
            materials.append(f'<material id="{name}" name="{name}"><instance_effect url="#{name}fx"/></material>')
            bindings.append(f'<instance_material symbol="{name}" target="#{name}"/>')
            triangles.append(f'<triangles count="{len(indices.split()) // 3}" material="{name}"><input semantic="VERTEX" source="#verts" offset="0"/>'
                             f'<p>{indices}</p></triangles>')
        dae = f"""<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<asset><unit meter="1" name="meter"/><up_axis>Z_UP</up_axis></asset>
<library_effects>{''.join(effects)}</library_effects><library_materials>{''.join(materials)}</library_materials>
<library_geometries><geometry id="mesh"><mesh><source id="pos">
<float_array id="xyz" count="12">0 0 0 1 0 0 0 1 0 0 0 1</float_array>
<technique_common><accessor source="#xyz" count="4" stride="3">
<param name="X" type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>
</accessor></technique_common></source><vertices id="verts"><input semantic="POSITION" source="#pos"/></vertices>
{''.join(triangles)}</mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="scene"><node><instance_geometry url="#mesh"><bind_material>
<technique_common>{''.join(bindings)}</technique_common></bind_material></instance_geometry></node></visual_scene>
</library_visual_scenes><scene><instance_visual_scene url="#scene"/></scene></COLLADA>"""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'input'
            source.mkdir()
            path = source / 'tetra.dae'
            path.write_text(dae)
            geometry = '<geometry><mesh filename="tetra.dae"/></geometry>'
            (source / 'arm.urdf').write_text(f'<robot name="arm"><link name="base"><visual>{geometry}</visual>'
                                             f'<collision>{geometry}</collision></link></robot>')
            subprocess.run([sys.executable, str(ROOT / 'tools/robots/convert_dae.py'), '--blender', blender,
                            str(path)], check=True)
            out = root / 'pack'
            import_urdf(source, out, name='arm')
            xml = out / 'arm/model.xml'
            model = mujoco.MjModel.from_xml_path(str(xml))
            self.assertEqual((model.ngeom, model.nmat), (3, 2))
            self.assertEqual(sorted(map(tuple, model.mat_rgba[:, :3])), [(0, 0, 1), (1, 0, 0)])
            scene = ET.parse(xml)
            vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
            for part in json.loads(path.with_suffix('.dae.parts.json').read_text()):
                mesh_file = 'meshes/mesh_' + digest(source / part['file']) + '.obj'
                mesh = scene.find(f"asset/mesh[@file='{mesh_file}']")
                geom = scene.find(f".//geom[@mesh='{mesh.get('name')}']")
                colour = model.mat(geom.get('material')).rgba
                self.assertEqual(list(colour[:3]), list(map(float, groups[part['name']][0].split())))
                points, faces = [], []
                for line in (source / part['file']).read_text().splitlines():
                    fields = line.split()
                    if fields[0] == 'v':
                        points.append(tuple(map(float, fields[1:])))
                    elif fields[0] == 'f':
                        faces.append(frozenset(points[int(i.split('/')[0]) - 1] for i in fields[1:]))
                indices = list(map(int, groups[part['name']][1].split()))
                self.assertCountEqual(faces, [frozenset(vertices[i] for i in indices[j:j + 3]) for j in range(0, len(indices), 3)])
            self.assertEqual(len(scene.findall(".//geom[@group='3']")), 1)
