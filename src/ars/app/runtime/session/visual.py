"""Export exact visual/collision geometry; editor resources use immutable raw arrays."""
import base64
import hashlib
import zlib
import time
import json
import sys
from ars.base.contracts.protocol.visual import SCENE_SCHEMA
from ars.world.render.scene import single_surface_world
from ars.world.render.stream import stream_capability
from ars.world.render.scene import DISPLAY_TYPES, display_mesh, mesh_material, mjcf_mesh, mjcf_mesh_uv, render_scene, tessellate


def describe(execution, publication=None):
    started=time.monotonic()
    import newton
    if hasattr(execution, 'layout'):
        raise ValueError('UI-01 visual mapping supports single-world scenes; Fleet not yet validated')
    model=execution.model
    owners={}
    for body in execution.config.bodies:
        owners[list(model.body_label).index(body.name)]={'entity_id':body.name,'link_id':None}
    starts=model.joint_q_start.numpy().tolist() if model.joint_count else []
    children=model.joint_child.numpy().tolist() if model.joint_count else []
    for instance,binding in zip(execution.config.robots,execution.bindings,strict=True):
        for link,coordinate in zip(instance.definition.joints,binding.coordinates,strict=True):
            owners[int(children[starts.index(coordinate)])]={'entity_id':instance.name,'link_id':link.name}
    # MJCF robots and passive objects (EX-S1) share the '<instance>/' body label prefix; objects have no bindings.
    for instance in [binding.instance for binding in execution.model_bindings]+[o.name for o in execution.config.objects]:
        for index,label in enumerate(model.body_label):
            if label.startswith(instance+'/'):
                owners[index]={'entity_id':instance,'link_id':label[len(instance)+1:]}
    for name,start,end in execution.rod_spans:
        for index in range(start,end):owners[index]={'entity_id':name,'link_id':str(index-start)}
    from ars.world.robots.tcp import descriptors
    robots=descriptors(execution) if execution.model_bindings else []
    static_names={s.name for s in execution.config.statics}
    shapes=[];unsupported=[];assets={}
    def pack(array,dtype):
        if publication is not None:return publication.array(array,dtype)
        raw=array.astype(dtype).tobytes()
        return {"data":base64.b64encode(zlib.compress(raw)).decode("ascii"),"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
    # Display/collider selection and mesh sources are shared with the viewport renderers (render.scene.render_scene).
    scene=render_scene(execution)
    for shape in scene.shapes:
        index,body,pose,scale=shape.index,shape.body,shape.local_pose,shape.scale
        visible,source_visible,display_fallback,collision=shape.visual,shape.source_visual,shape.display_fallback,shape.collision
        name=shape.type
        if name not in DISPLAY_TYPES:
            unsupported.append({'shape_index':index,'type':name,'reason':'geometry exporter not implemented'})
            continue
        fixed_name=shape.label if shape.label in static_names else 'ground'
        owner={'entity_id':fixed_name,'link_id':None} if body<0 else owners.get(body)
        if owner is None:
            unsupported.append({'shape_index':index,'type':name,'reason':'entity ownership not mapped'})
            continue
        geometry={}
        material=mesh_material(scene.meshes,shape)
        textured=shape.material is not None and shape.material.get('path') is not None and 'base_color_texture' in material
        if textured or name in ('MESH','CONVEX_MESH','ELLIPSOID','CONE','HFIELD'):
            if name in ('MESH','CONVEX_MESH'):
                source=scene.meshes[index]
                # Shown meshes use crease-split render copies; colliders stay exact.
                points,faces=display_mesh(scene.meshes,shape)[:2] if visible else (source.vertices,source.indices)
            else:
                points,faces=tessellate(name,scale,source=scene.meshes.get(index))
            if textured and name not in ('MESH','CONVEX_MESH'):
                points,faces,_,uvs=mjcf_mesh(scene.meshes,shape)
            vertices=pack(points,'<f4');indices=pack(faces,'<u4')
            key=vertices['sha256']+'-'+indices['sha256']
            assets[key]={'encoding':'raw-le' if publication is not None else 'zlib-base64-le','vertices':vertices,'indices':indices}
            geometry={'asset_id':key}
            if textured:
                import numpy as np
                from PIL import Image
                if name in ('MESH','CONVEX_MESH'):
                    remap=display_mesh(scene.meshes,shape)[3] if visible else None
                    uvs=source.uvs
                    if remap is not None:uvs=uvs[remap]
                    uvs=mjcf_mesh_uv(uvs,shape)
                image=np.asarray(Image.open(material['base_color_texture']['path']).convert('RGBA'))
                uv_resource=pack(uvs,'<f4')
                textured_key=key+'-'+uv_resource['sha256']
                assets[textured_key]=assets[key]
                geometry.update(asset_id=textured_key,uvs=uv_resource,texture=pack(image.view('<u4').reshape(image.shape[:2]),'<u4'),
                                texture_size=[image.shape[1],image.shape[0]],rgba=list(material['base_color'])+[material['alpha']])
        shapes.append({**geometry,'shape_index':index,'body_index':body,'world_id':0,**owner,'type':name,
                       'local_pose':pose,'scale':scale,'visual':visible,'source_visual':source_visible,'display_fallback':display_fallback,'collision':collision,'color':shape.color,'role':'visual+collision' if visible and collision else ('visual' if visible else 'collision')})
    deformables=deformable_descriptors(execution,publication)
    draggable=[dict(name=d['body'],body_index=d['body_index']) for d in execution.rigid_drag_state()]
    result={'schema':SCENE_SCHEMA,'config_sha256':execution.config.sha256,'world_count':1,
            'static_entities':[s.name for s in execution.config.statics],
            'editable_statics':[dict(name=s.name,position=execution.static_positions()[s.name][:3],quaternion=list(s.quaternion)) for s in execution.config.statics if s.name in execution.static_positions() and execution.static_position_capability()['supported']],
            'units':{'length':'m','up':'Z','quaternion':'xyzw'},'shapes':shapes,'unsupported':unsupported,'robots':robots,'assets':assets,'deformables':deformables,'draggable_bodies':draggable,
            'designated_cameras':[c.id for c in execution.config.camera_rig.cameras] if execution.config.camera_rig else [],
            'cameras':[c.to_dict() for c in execution.config.camera_rig.cameras] if execution.config.camera_rig else [],
            'sensor_outputs':False,'control_dt_s':1./execution.config.control_hz,
            'capabilities':{'checkpoints':{'enabled':execution.checkpoints_enabled,'protocol':'ars.command.v2' if execution.checkpoints_enabled else 'ars.command.v1'},'control_history':execution.checkpoint_protocol!='operations','static_position':execution.static_position_capability(),'rigid_view':True,'joint_view':bool(execution.bindings),'geometry_role':'visual-and-collision',
                            'play':True,'physical_drag':bool(draggable),'tcp':bool(robots),'dynamic_mesh':bool(deformables),'particle_constraints':any(d['sets'] for d in deformables),
                            'observe_cameras':single_surface_world(execution) is None,
                            'render_stream':stream_capability(execution)}}
    print('ARS_EXPORT '+json.dumps(dict(elapsed_s=time.monotonic()-started,shapes=len(shapes),assets=len(assets),raw_bytes=sum(a[f]['bytes'] for a in assets.values() for f in ('vertices','indices')),base64_bytes=sum(len(a[f].get('data','')) for a in assets.values() for f in ('vertices','indices')))),file=sys.stderr,flush=True)
    return result


def deformable_descriptors(execution, publication=None):
    """Send topology once; all moving vertices come from the owner state stream."""
    topology=execution.topology_snapshot()['entities']
    backend='newton'
    if execution.config.fba is not None:backend='ars-fba'
    if execution.config.host is not None:
        actor=execution.host_snapshot()['actor'];backend='superdex'
        topology=[dict(name=actor['name'],start=0,end=len(actor['rest']),triangles=actor['triangles'],kind=actor['kind'])]
    result=[]
    for entry in topology:
        name=entry['name'];sets=[]
        for config in execution.config.cloths+execution.config.softs:
            if config.name==name:
                for selection in config.sets:
                    bound=execution.particle_boundary('inspect',name,selection.name)
                    sets.append(dict(name=selection.name,indices=bound['indices'],fixed=bound['fixed']))
        radius=next((r.radius for r in execution.config.rods if r.name==name),0.002)
        cloth=next((c for c in execution.config.cloths if c.name==name),None)
        surface=({'surface_thickness':2*cloth.particle_radius}
                 if cloth is not None and execution.config.fba is not None else {})
        triangles=entry['triangles']
        if publication is not None:
            import numpy as np
            triangles=publication.array(np.asarray(triangles,dtype='<u4').reshape(-1,3),'<u4')
            for selection in sets:
                selection['indices']=publication.array(np.asarray(selection['indices'],dtype='<u4'),'<u4')
        result.append(dict(**surface,entity_id=name,world_id=0,start=entry['start'],end=entry['end'],
                           triangles=triangles,radius=radius,backend=backend,sets=sets,
                           coupling=execution.config.fba_coupling.direction if execution.config.fba_coupling else "one_way" if execution.config.one_way else "two_way" if execution.config.host else "native"))
    return result
