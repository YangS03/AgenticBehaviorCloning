"""Run in Blender to regenerate the bevelled gripper, spindle and cutter meshes."""
from pathlib import Path

import bpy

ROOT = Path(__file__).parent


def part(name, blocks):
    lines = []
    offset = 1
    for position, size, radius in blocks:
        bpy.ops.mesh.primitive_cube_add(location=position)
        obj = bpy.context.object
        obj.dimensions = size
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        bevel = obj.modifiers.new('edge', 'BEVEL')
        bevel.width, bevel.segments = radius, 3
        bpy.ops.object.modifier_apply(modifier=bevel.name)
        mesh = obj.data
        mesh.calc_loop_triangles()
        lines.extend('v %.7f %.7f %.7f' % tuple(v.co) for v in mesh.vertices)
        lines.extend('f %d %d %d' % tuple(i+offset for i in t.vertices) for t in mesh.loop_triangles)
        offset += len(mesh.vertices)
    (ROOT/(name+'.obj')).write_text('\n'.join(lines)+'\n')


part('jaw', [((0,0,0), (.007,.010,.016), .001),
             ((0,0,.017), (.006,.009,.025), .002)])
part('wrist', [((0,0,.039), (.039,.018,.024), .006),
               ((0,0,.079), (.021,.016,.060), .006)])
part('spindle', [((0,0,-.093), (.019,.019,.114), .006),
                 ((0,0,-.1555), (.066,.066,.016), .007)])
part('cutter', [((.026,0,.030), (.02,.02,.022), .004),
                ((.056,0,.030), (.061,.026,.021), .006),
                ((.010,0,.012), (.020,.006,.003), .001),
                ((.019,0,.018), (.006,.006,.014), .001)])
part('edge', [((.001,.003,0), (.002,.006,.024), .0004)])
part('stand', [((0,0,-.118), (.105,.105,.014), .006),
               ((0,0,-.054), (.018,.018,.124), .006),
               ((0,0,.006), (.022,.022,.012), .005)])
