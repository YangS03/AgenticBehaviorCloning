"""Generate detailed Blender OBJ+MTL props for the three threaded-engagement examples:
  1. bulb-socket: turned walnut/brass E26 lamp socket + A19 glass bulb (separate glass & helical-ridged brass base)
  2. bottle-cap:  contoured cobalt PET bottle with threaded neck + 24-rib knurled polypropylene cap
  3. nut-bolt:    machined brushed-steel flange & helical-ridged vertical bolt + chamfered hex nut with through-bore

Run headless:
    blender --background --python blender_props.py -- <out_dir>
"""
import math
import sys
from pathlib import Path
import bpy
import bmesh
from mathutils import Matrix, Vector


def _clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _material(name, rgba, metallic=0.0, roughness=0.4):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = rgba
        bsdf.inputs["Metallic"].default_value = metallic
        bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _lathe(name, profile_rz, segs=48, mat=None, closed_bottom=True, closed_top=True, twist_ridges=0, ridge_amp=0.0,
           helix_pitch=0.0, helix_amp=0.0, helix_z_range=None):
    """Create a smooth surface of revolution from [(r, z), ...] with optional vertical ribs or helical thread ridges."""
    bm = bmesh.new()
    rings = []
    for r0, z in profile_rz:
        ring = []
        for i in range(segs):
            th = 2.0 * math.pi * i / segs
            r = r0
            if twist_ridges and ridge_amp > 0.0:
                r += ridge_amp * math.cos(twist_ridges * th)
            if helix_pitch > 0.0 and helix_amp > 0.0 and helix_z_range is not None:
                z_lo, z_hi = helix_z_range
                if z_lo <= z <= z_hi:
                    # Smooth envelope at ends of threaded zone
                    t_env = min((z - z_lo) / (0.5 * helix_pitch), (z_hi - z) / (0.5 * helix_pitch), 1.0)
                    phase = 2.0 * math.pi * (z / helix_pitch) - th
                    r += helix_amp * max(0.0, t_env) * math.sin(phase)
            ring.append(bm.verts.new((r * math.cos(th), r * math.sin(th), z)))
        rings.append(ring)

    for j in range(len(rings) - 1):
        r1, r2 = rings[j], rings[j + 1]
        for i in range(segs):
            ni = (i + 1) % segs
            bm.faces.new((r1[i], r1[ni], r2[ni], r2[i]))

    if closed_bottom and profile_rz[0][0] > 1e-6:
        c = bm.verts.new((0.0, 0.0, profile_rz[0][1]))
        r0 = rings[0]
        for i in range(segs):
            bm.faces.new((r0[(i + 1) % segs], r0[i], c))
    if closed_top and profile_rz[-1][0] > 1e-6:
        c = bm.verts.new((0.0, 0.0, profile_rz[-1][1]))
        rt = rings[-1]
        for i in range(segs):
            bm.faces.new((rt[i], rt[(i + 1) % segs], c))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def _export_obj(out_path, objs):
    bpy.ops.object.select_all(action='DESELECT')
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.wm.obj_export(
        filepath=str(out_path),
        export_selected_objects=True,
        export_materials=True,
        export_normals=True,
        export_uv=True,
        forward_axis='Y',
        up_axis='Z',
    )


def build_bulb_socket(out_dir):
    _clear()
    # 1. Lamp socket: walnut pedestal (z=0..0.022) + hollow brass E26 holder (z=0.022..0.056, inner bore r=0.0145)
    walnut = _material("WalnutBase", (0.20, 0.11, 0.06, 1.0), metallic=0.0, roughness=0.45)
    brass = _material("BrushedBrass", (0.80, 0.62, 0.26, 1.0), metallic=0.88, roughness=0.28)
    porcelain = _material("PorcelainInner", (0.90, 0.89, 0.85, 1.0), metallic=0.0, roughness=0.25)

    ped_profile = [
        (0.048, 0.000), (0.049, 0.003), (0.048, 0.012), (0.044, 0.018),
        (0.036, 0.021), (0.025, 0.022),
    ]
    ped = _lathe("socket_pedestal", ped_profile, segs=48, mat=walnut)

    # Hollow brass socket cup (outer r=0.021, inner bore r=0.0145, mouth at z=0.056, cavity floor at z=0.025)
    cup_profile = [
        (0.022, 0.022), (0.022, 0.028), (0.0205, 0.030), (0.0205, 0.051),
        (0.0215, 0.053), (0.021, 0.056), (0.0165, 0.056), (0.0145, 0.054),
        (0.0145, 0.026),
    ]
    cup = _lathe("socket_cup", cup_profile, segs=48, mat=brass, closed_top=False)
    floor = _lathe("socket_floor", [(0.0145, 0.025), (0.0145, 0.026)], segs=32, mat=porcelain)
    _export_obj(out_dir / "lamp_socket.obj", [ped, cup, floor])

    # 2. Light bulb metal base (local origin = center of grip zone z=0; base extends z=-0.056..-0.028, mouth at -0.028)
    _clear()
    brass_base = _material("BulbBrass", (0.83, 0.66, 0.28, 1.0), metallic=0.92, roughness=0.24)
    insulator = _material("BlackCeramic", (0.06, 0.06, 0.07, 1.0), metallic=0.0, roughness=0.35)
    solder = _material("SolderTip", (0.72, 0.74, 0.76, 1.0), metallic=0.95, roughness=0.20)

    # Helical brass E26 screw base: z = -0.050..-0.026 (24 mm tall, r=0.0128, pitch=0.0036)
    base_prof = [(0.0115, -0.051)] + [(0.0126, -0.050 + 0.024 * k / 28) for k in range(29)] + [(0.0138, -0.024)]
    metal = _lathe("bulb_screw_base", base_prof, segs=48, mat=brass_base,
                   helix_pitch=0.0036, helix_amp=0.00075, helix_z_range=(-0.049, -0.027))
    ins_prof = [(0.0045, -0.055), (0.0085, -0.054), (0.0115, -0.051)]
    ins = _lathe("bulb_insulator", ins_prof, segs=32, mat=insulator)
    tip_prof = [(0.001, -0.0565), (0.0045, -0.055)]
    tip = _lathe("bulb_tip", tip_prof, segs=24, mat=solder)
    _export_obj(out_dir / "bulb_base.obj", [metal, ins, tip])

    # 3. Light bulb A19 glass globe (separate OBJ so behavior.look turns it glowing warm amber on seated!)
    _clear()
    glass = _material("FrostedGlass", (0.95, 0.94, 0.90, 1.0), metallic=0.0, roughness=0.22)
    # Pear-shaped A19 globe: z=-0.024 -> +0.044, max radius 0.024 m (48 mm diameter -> fits Franka gripper cleanly!)
    glass_prof = [
        (0.0138, -0.024), (0.0155, -0.018), (0.0188, -0.010), (0.0222, -0.002),
        (0.0240, 0.006), (0.0242, 0.014), (0.0232, 0.022), (0.0205, 0.030),
        (0.0160, 0.037), (0.0095, 0.042), (0.0025, 0.0445),
    ]
    globe = _lathe("bulb_globe", glass_prof, segs=48, mat=glass)
    _export_obj(out_dir / "bulb_glass.obj", [globe])


def build_bottle_cap(out_dir):
    # 1. Contoured cobalt-blue PET bottle: height 0.130 m, body r=0.032, neck r=0.0128 with helical ridges z=0.114..0.129
    _clear()
    pet = _material("CobaltPET", (0.14, 0.42, 0.72, 1.0), metallic=0.0, roughness=0.16)
    ring_mat = _material("NeckRing", (0.88, 0.22, 0.20, 1.0), metallic=0.0, roughness=0.35)

    body_prof = [
        (0.030, 0.000), (0.032, 0.004), (0.032, 0.055), (0.029, 0.070),
        (0.031, 0.085), (0.028, 0.096), (0.021, 0.104), (0.015, 0.109),
        (0.0135, 0.111),
    ]
    neck_prof = [(0.0126, 0.111 + 0.019 * k / 24) for k in range(25)] + [
        (0.0115, 0.130), (0.0105, 0.129), (0.0105, 0.111),
    ]
    bottle = _lathe("bottle_body", body_prof + neck_prof, segs=48, mat=pet, closed_top=False,
                    helix_pitch=0.0030, helix_amp=0.00065, helix_z_range=(0.114, 0.128))
    collar = _lathe("bottle_collar", [(0.0135, 0.1095), (0.0158, 0.110), (0.0158, 0.112), (0.0135, 0.1125)],
                    segs=48, mat=ring_mat)
    _export_obj(out_dir / "bottle.obj", [bottle, collar])

    # 2. Ribbed red polypropylene cap: local origin at center, height 0.020 m (z=-0.010..+0.010), outer r=0.0185, hollow r=0.014
    _clear()
    cap_mat = _material("RedPolyprop", (0.85, 0.16, 0.15, 1.0), metallic=0.0, roughness=0.38)
    cap_outer = [
        (0.0178, -0.010), (0.0183, -0.008), (0.0183, 0.007), (0.0170, 0.0095), (0.0155, 0.010),
    ]
    cap_inner = [
        (0.0142, 0.0075), (0.0142, -0.0095), (0.0178, -0.010),
    ]
    outer = _lathe("cap_outer", cap_outer, segs=72, mat=cap_mat, closed_bottom=False, closed_top=True,
                   twist_ridges=24, ridge_amp=0.00055)
    inner = _lathe("cap_inner", [(0.0142, -0.010), (0.0142, 0.0075)], segs=36, mat=cap_mat,
                   closed_bottom=False, closed_top=True)
    lip = _lathe("cap_lip", [(0.0142, -0.010), (0.0178, -0.010)], segs=36, mat=cap_mat,
                 closed_bottom=False, closed_top=False)
    _export_obj(out_dir / "bottle_cap.obj", [outer, inner, lip])


def build_nut_bolt(out_dir):
    # 1. Machined steel flange + vertical M22-scale threaded bolt: flange z=0..0.020, bolt shank z=0.020..0.078 (r=0.0105)
    _clear()
    steel_dark = _material("MachinedFlange", (0.28, 0.30, 0.34, 1.0), metallic=0.82, roughness=0.38)
    steel_bright = _material("BrushedSteel", (0.76, 0.78, 0.81, 1.0), metallic=0.92, roughness=0.22)

    # Octagonal chamfered flange base
    flange = _lathe("steel_flange", [(0.046, 0.000), (0.048, 0.002), (0.048, 0.018), (0.045, 0.020)],
                    segs=8, mat=steel_dark)
    # Washer seat collar
    washer = _lathe("bolt_washer", [(0.024, 0.020), (0.024, 0.023), (0.011, 0.023)], segs=36, mat=steel_bright)
    # Threaded bolt shank (z=0.023..0.075, r=0.0104, pitch=0.003, chamfered tip)
    shank_prof = [(0.0104, 0.023 + 0.049 * k / 40) for k in range(41)] + [(0.0085, 0.0745), (0.0070, 0.0755)]
    shank = _lathe("bolt_shank", shank_prof, segs=48, mat=steel_bright,
                   helix_pitch=0.0030, helix_amp=0.00075, helix_z_range=(0.026, 0.071))
    _export_obj(out_dir / "bolt_fixture.obj", [flange, washer, shank])

    # 2. Chamfered stainless-steel hex nut: across-flats 36 mm (r_flat=0.018 -> r_corner=0.0208), height 0.018 (-0.009..+0.009), bore r=0.0114
    _clear()
    nut_mat = _material("StainlessNut", (0.80, 0.82, 0.85, 1.0), metallic=0.94, roughness=0.20)
    bm = bmesh.new()
    r_out = 0.018 / math.cos(math.pi / 6.0)  # 0.02078 m across corners, 36 mm across flats
    r_ch = 0.0176
    r_in = 0.0115
    h = 0.009
    ch = 0.0018
    # Build hex outer ring with chamfered top & bottom + circular 24-seg bore
    # Use 24 segments mapping smoothly onto the hexagon (4 segs per flat) so top/bottom annular faces stitch 1-to-1!
    N = 24
    def hex_r(th):
        a = ((th + math.pi / 6.0) % (math.pi / 3.0)) - math.pi / 6.0
        return 0.018 / math.cos(a)

    layers = [
        (lambda th: r_in, -h),
        (lambda th: min(hex_r(th), r_ch), -h),
        (hex_r, -h + ch),
        (hex_r, h - ch),
        (lambda th: min(hex_r(th), r_ch), h),
        (lambda th: r_in, h),
    ]
    rings = []
    for rfn, z in layers:
        ring = []
        for i in range(N):
            th = 2.0 * math.pi * i / N
            r = rfn(th)
            ring.append(bm.verts.new((r * math.cos(th), r * math.sin(th), z)))
        rings.append(ring)
    for j in range(len(rings)):
        r1 = rings[j]
        r2 = rings[(j + 1) % len(rings)]
        for i in range(N):
            ni = (i + 1) % N
            bm.faces.new((r1[i], r1[ni], r2[ni], r2[i]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new("hex_nut")
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new("hex_nut", mesh)
    bpy.context.collection.objects.link(obj)
    obj.data.materials.append(nut_mat)
    _export_obj(out_dir / "hex_nut.obj", [obj])


def main():
    argv = sys.argv
    out_dir = Path(argv[argv.index("--") + 1]) if "--" in argv else Path("./meshes")
    out_dir.mkdir(parents=True, exist_ok=True)
    build_bulb_socket(out_dir)
    build_bottle_cap(out_dir)
    build_nut_bolt(out_dir)
    print(f"Exported Blender props to {out_dir}")


if __name__ == "__main__":
    main()
