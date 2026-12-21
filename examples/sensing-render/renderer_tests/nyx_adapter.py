"""Example-only bridge: Newton shape state -> Nyx 0.1.9 shared GPU buffers.

Coordinate and buffer lifecycle follow the published gs-nyx-plugin 0.1.10.
No Genesis import, solver, or scene is used.
"""
from pathlib import Path
import math
import numpy as np
import torch
import warp as wp
import newton
from gs_nyx import nyx_py_renderer as npr, nyx_py_sdk as nps
from gs_nyx.nyx_external_memory import NyxExternalMemoryImporter
from ars.world.render.nyx.nyx_device import select_adapter
from ars.world.render.cameras import xform_from_matrix


@wp.kernel
def write_shapes(shape_ids: wp.array(dtype=wp.int32),
                 body_ids: wp.array(dtype=wp.int32),
                 local: wp.array(dtype=wp.transform),
                 bodies: wp.array(dtype=wp.transform),
                 pos: wp.array(dtype=wp.vec3),
                 rot: wp.array(dtype=wp.vec4)):
    i = wp.tid()
    shape = shape_ids[i]
    world = local[shape]
    body = body_ids[shape]
    if body >= 0:
        world = bodies[body] * world
    q = wp.transform_get_rotation(world)
    pos[i] = wp.transform_get_translation(world)
    rot[i] = wp.vec4(q[3], q[0], q[1], q[2])


def sdk_vec(values):
    return nps.float3(*map(float, values))


class NyxAdapter:
    def __init__(self, execution, cameras, folder, *, spp=16, material_specs=None, scene_setup=None, denoise=False, render_mode=None):
        self.execution = execution
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.imports = []
        self.views = {}
        self.images = []
        self.importer = None
        self.renderer = None
        self.shape_ids = []
        self.uuids = []
        self.cameras = cameras
        self.render_count = 0
        self.closed = False
        self.timings = []
        self.stage_timings = []
        self.material_specs = material_specs or {}
        self.scene_setup = scene_setup
        self.denoise = denoise
        self.render_mode = render_mode or npr.ERenderMode.FastPathTracer
        for camera, _ in cameras:
            fx, fy, cx, cy = camera.calibration()
            if not (abs(fx-fy) < 1e-6 and abs(cx-(camera.width-1)/2) < 1e-6
                    and abs(cy-(camera.height-1)/2) < 1e-6):
                raise ValueError("Nyx experiment requires equal focal lengths and centered pixel intrinsics")
        try:
            self._build(spp)
        except BaseException:
            self.close()
            raise

    def _build(self, spp):
        nps.startup()
        self.scene = scene = nps.SceneAsset()
        scene.rootFolder = self.folder.as_posix() + "/"
        model = self.execution.model
        sites = {i for binding in self.execution.model_bindings for i in binding.sites.values()}
        flags = model.shape_flags.numpy()
        body_ids = model.shape_body.numpy()
        visible_bodies = {int(body_ids[i]) for i in range(model.shape_count)
                          if i not in sites and flags[i] & int(newton.ShapeFlags.VISIBLE)}
        self.shape_ids = [i for i in range(model.shape_count) if i not in sites and
                          (flags[i] & int(newton.ShapeFlags.VISIBLE) or
                           (int(body_ids[i]) >= 0 and int(body_ids[i]) not in visible_bodies
                            and flags[i] & int(newton.ShapeFlags.COLLIDE_SHAPES)))]
        scene.instance_resize(len(self.shape_ids))
        types, scales = model.shape_type.numpy(), model.shape_scale.numpy()
        palette = [(0.85, 0.10, 0.06), (0.06, 0.7, 0.12), (0.08, 0.2, 0.85)]
        for slot, shape in enumerate(self.shape_ids):
            instance = scene.get_instance(slot)
            instance.uuid = nps.generate_uuid()
            self.uuids.append(instance.uuid)
            instance.name = f"shape_{shape}"
            instance.position = sdk_vec((0, 0, 0))
            instance.rotation = nps.quaternion(0, 0, 0, 1)
            kind = newton.GeoType(int(types[shape]))
            scale = scales[shape]
            if kind == newton.GeoType.PLANE:
                instance.type = nps.EInstanceType.Primitive
                instance.primitive_type = nps.EPrimitiveType.Plane
                instance.scale = sdk_vec((20., 1., 20.))
            elif kind == newton.GeoType.BOX:
                instance.type = nps.EInstanceType.Primitive
                instance.primitive_type = nps.EPrimitiveType.Box
                instance.scale = nps.float3_z_up_to_y_up_a(sdk_vec(2 * scale))
            elif kind == newton.GeoType.SPHERE:
                instance.type = nps.EInstanceType.Primitive
                instance.primitive_type = nps.EPrimitiveType.Sphere
                instance.scale = sdk_vec([scale[0]] * 3)
            elif kind == newton.GeoType.MESH:
                source = model.shape_source[shape]
                file = self.folder / f"mesh-{shape}.obj"
                with file.open("w", encoding="ascii") as out:
                    for v in np.asarray(source.vertices):
                        out.write("v " + " ".join(map(str, v)) + "\n")
                    normals = getattr(source, 'normals', None)
                    uvs = getattr(source, 'uvs', None)
                    if normals is not None:
                        for v in np.asarray(normals):
                            out.write("vn " + " ".join(map(str, v)) + "\n")
                    if uvs is not None:
                        for v in np.asarray(uvs):
                            out.write("vt " + " ".join(map(str, v)) + "\n")
                    for face in np.asarray(source.indices).reshape(-1, 3):
                        def obj_index(i):
                            k=str(int(i)+1)
                            return k+('/'+(k if uvs is not None else '')+'/'+k if normals is not None else '/'+k if uvs is not None else '')
                        out.write("f " + " ".join(obj_index(i) for i in face) + "\n")
                instance.type = nps.EInstanceType.Mesh
                instance.mesh_uri = file.as_posix()
                instance.convertAxis = True
                instance.scale = nps.float3_z_up_to_y_up_a(sdk_vec(scale))
            else:
                raise ValueError(f"Unimplemented experiment geometry: {kind.name}")
            material = nps.MaterialAsset()
            material.set_properties(nps.EMaterialProperty.AlbedoColor)
            material.albedoColor = nps.float4(*(palette[(shape-1) % 3] if body_ids[shape] >= 0 else (0.5, 0.5, 0.5)), 1.)
            material.set_properties(nps.EMaterialProperty.PerceptualRoughness)
            material.perceptualRoughness = 0.6
            spec = self.material_specs.get(shape, {})
            if 'color' in spec:
                material.albedoColor = nps.float4(*spec['color'],1.)
            for key, prop, field in [('roughness','PerceptualRoughness','perceptualRoughness'),('metallic','Metalness','metalness'),('texture','AlbedoTexture','albedoTexture')]:
                if key in spec:
                    material.set_properties(getattr(nps.EMaterialProperty,prop))
                    setattr(material,field,spec[key])
            if 'emission' in spec:
                material.set_properties(nps.EMaterialProperty.Emission)
                material.emission=sdk_vec(spec['emission'])
            if spec.get('double_sided'):
                material.set_properties(nps.EMaterialProperty.Sidedness)
                material.sidedness=nps.EMaterialSidedness.Double
            instance.matOverride = material
            scene.set_instance(slot, instance)
        scene.camera_resize(len(self.cameras))
        for i, (camera, optical) in enumerate(self.cameras):
            asset = scene.get_camera(i)
            asset.uuid = nps.generate_uuid()
            profile = nps.CameraProfileAsset()
            profile.set_fov_y(2 * math.atan(camera.height / (2 * camera.calibration()[1])))
            profile.sensor.sensorResolutionY = camera.height
            profile.colorManagement.toneMapper = nps.EToneMapper.Reinhard
            profile_path = self.folder / f"profile-{i}.json"
            nps.export_camera_profile_file(profile_path.as_posix(), profile)
            asset.cameraProfileURI = profile_path.as_posix()
            asset.position = nps.float3_z_up_to_y_up_a(sdk_vec(optical[:3, 3]))
            gl = optical.copy()
            gl[:3, :3] = gl[:3, :3] @ np.diag([1., -1., -1.])
            q = xform_from_matrix(gl)[3:]
            rotation = nps.quaternion_z_up_to_y_up_a(nps.quaternion(*map(float, q)))
            asset.rotation = nps.quaternion_mul(nps.quaternion(.5, .5, .5, .5), nps.quaternion_conjugate(rotation))
            asset.resolution = nps.uint2(camera.width, camera.height)
            asset.nearPlane, asset.farPlane = .01, 100.
            asset.spp, asset.denoise = spp, self.denoise
            asset.antiAliasing = nps.EAntiAliasing.Off
            scene.set_camera(i, asset)
        scene.light_resize(1)
        light = scene.get_light(0)
        light.uuid = nps.generate_uuid()
        light.type = nps.ELightType.Directional
        light.directional_direction = nps.float3_z_up_to_y_up_a(sdk_vec((-1, 1, -1)))
        light.color = sdk_vec((1., 1., 1.))
        light.intensity = 3.
        light.unit = nps.ELightUnit.Lux
        light.shadow = True
        scene.set_light(0, light)
        if self.scene_setup is not None:
            self.scene_setup(scene,self.folder)
        scene_path = self.folder / "scene.json"
        nps.export_scene_file(scene_path.as_posix(), scene)
        self.renderer = npr.NyxRenderer()
        params = npr.BridgeStartupParams()
        params.openWindow = False
        params.maxViewportWidth = max(c.width for c, _ in self.cameras)
        params.maxViewportHeight = max(c.height for c, _ in self.cameras)
        params.renderMode = self.render_mode
        params.devicePickOptions.strategy = nps.EPickStrategy.AdapterID
        params.devicePickOptions.data = select_adapter(model.device.uuid)
        self.renderer.startup(params)
        self.importer = NyxExternalMemoryImporter.create(self.renderer.device_identity(), self.renderer.external_memory_handle_type())
        if self.importer.device_index != model.device.ordinal:
            raise ValueError("Newton/Nyx GPU mismatch")
        desc = npr.BridgeSceneDesc()
        desc.reference_resize(len(self.shape_ids))
        for i, uuid in enumerate(self.uuids):
            ref = desc.get_reference(i)
            ref.targetUUID, ref.nodeName = uuid, f"shape_{self.shape_ids[i]}"
            desc.set_reference(i, ref)
        if not self.renderer.load_scene(scene, desc):
            raise RuntimeError("Nyx scene load failed")
        if scene.env_map_size():
            if not self.renderer.set_env_map(0):
                raise RuntimeError("Nyx HDR environment selection failed")
        for name, shape in (("CamPos", (1,len(self.cameras),3)), ("CamRot", (1,len(self.cameras),4)),
                            ("RigidGeomPos", (1,len(self.shape_ids),3)), ("RigidGeomRot", (1,len(self.shape_ids),4))):
            self.views[name] = self._view(name, shape)
        self.color = self._view("CameraColor", (int(self.renderer.color_output_size()),), torch.uint8)
        for i, (camera, _) in enumerate(self.cameras):
            offset, stride = self.renderer.color_slot(i)
            self.images.append(torch.as_strided(self.color, (1,camera.height,camera.width,3),
                                (stride,camera.width*3,3,1), storage_offset=offset))
        self.ids_wp = wp.array(self.shape_ids, dtype=wp.int32, device=model.device)
        self.pos_wp = wp.from_torch(self.views["RigidGeomPos"][0], dtype=wp.vec3)
        self.rot_wp = wp.from_torch(self.views["RigidGeomRot"][0], dtype=wp.vec4)

    def _view(self, name, shape, dtype=torch.float32):
        imported = self.importer.import_buffer(self.renderer.export_buffer(getattr(npr.EBridgeBuffer, name)))
        self.imports.append(imported)
        tensor = imported.tensor(shape, dtype)
        tensor.zero_()
        return tensor

    def render(self, state, cameras, *, debug=False):
        import time
        start = time.perf_counter()
        self.renderer.set_render_mode(npr.ERenderMode.Debug if debug else self.render_mode)
        if debug:
            self.renderer.set_debug_view(npr.EDebugView.Albedo)
        self.renderer.update()
        model = self.execution.model
        wp.launch(write_shapes, dim=len(self.shape_ids), inputs=[self.ids_wp, model.shape_body,
                  model.shape_transform, state.body_q, self.pos_wp, self.rot_wp], device=model.device)
        wp.synchronize_device(model.device)
        for i, (_, optical) in enumerate(cameras):
            gl = optical.copy()
            gl[:3, :3] = gl[:3, :3] @ np.diag([1., -1., -1.])
            pose = xform_from_matrix(gl)
            self.views["CamPos"][0, i] = torch.tensor(pose[:3], dtype=torch.float32, device=self.importer.torch_device)
            self.views["CamRot"][0, i] = torch.tensor(pose[[6,3,4,5]], dtype=torch.float32, device=self.importer.torch_device)
        self.importer.synchronize()
        self.renderer.update_scene()
        submitted = time.perf_counter()
        if not self.renderer.render_batch():
            raise RuntimeError("Nyx render_batch failed")
        rendered = time.perf_counter()
        result = {c.id: self.images[i][0].cpu().numpy().copy() for i, (c, _) in enumerate(cameras)}
        copied = time.perf_counter()
        self.render_count += 1
        self.timings.append(time.perf_counter()-start)
        self.stage_timings.append(dict(sync_and_update_s=submitted-start,render_batch_s=rendered-submitted,readback_s=copied-rendered))
        return result

    def pick(self, camera_index, x, y):
        point, ref = nps.float3(0.,0.,0.), npr.SceneReference()
        if not self.renderer.pick_pixel(camera_index, nps.uint2(x,y), point, ref):
            return None
        point = nps.float3_y_up_a_to_z_up(point)
        return dict(position=[point.x,point.y,point.z],
                    shape=self.shape_ids[self.uuids.index(ref.targetUUID)] if ref.targetUUID in self.uuids else None,
                    uuid=ref.targetUUID,node=ref.nodeName)

    def close(self):
        if self.closed:
            return
        self.closed = True
        if self.importer is not None:
            self.importer.synchronize()
        self.pos_wp = self.rot_wp = self.ids_wp = None
        self.views.clear()
        self.images.clear()
        self.color = None
        for imported in self.imports:
            imported.release()
        self.imports.clear()
        if self.importer is not None:
            self.importer.close()
            self.importer = None
        if self.renderer is not None:
            self.renderer.shutdown()
            self.renderer = None
