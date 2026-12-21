"""Straight-through transmission of a thin dielectric in the Nyx two-pass bridge."""
import numpy as np
import warp as wp


def composite(session):
    from .sheet_weights import Sheet, sheet_weights
    front = [image.float() for image in draw_layers(session)]
    device = session.execution_device
    sheets = []
    for span, mesh, ior, weight in session.sheet_meshes:
        wp.copy(mesh.points, session.vertices[span])
        mesh.refit()
        sheet = Sheet()
        sheet.mesh, sheet.ior, sheet.weight = mesh.id, ior, weight
        sheet.local = wp.transform_identity()
        sheets.append(sheet)
    rigid = [slot for slot in session.rigid_sheets if slot not in (session.hidden or ())]
    if rigid:
        positions, rotations = session.pos.numpy(), session.rot.numpy()
        for slot in rigid:
            mesh, ior, weight = session.rigid_sheets[slot]
            q = rotations[slot]
            sheet = Sheet()
            sheet.mesh, sheet.ior, sheet.weight = mesh.id, ior, weight
            sheet.local = wp.transform_inverse(wp.transform(wp.vec3(*positions[slot]), wp.quat(*q[1:], q[0])))
            sheets.append(sheet)
    if not sheets:
        return [im.byte() for im in front]
    try:
        for span, _, _, _ in session.sheet_meshes:
            session.vertices[span].zero_()
        if rigid:
            session.views['RigidGeomPos'][0, rigid] = -1000.
        wp.synchronize_device(device)
        session.renderer.update()
        back = draw_layers(session)
    finally:
        for span, mesh, _, _ in session.sheet_meshes:
            wp.copy(session.vertices[span], mesh.points)
        for slot in rigid:
            session.pos[slot:slot+1].assign(positions[slot:slot+1])
        wp.synchronize_device(device)
    layers = wp.array(sheets, dtype=Sheet, device=device)
    images = []
    for a, b, pose, (width, height, focal, near) in zip(front, back, session.opticals, session.key[0]):
        gain = wp.empty((height, width), dtype=float, device=device)
        pose = np.asarray(pose)
        wp.launch(sheet_weights, gain.shape, [layers, wp.mat33(*pose[:3,:3].ravel()), wp.vec3(*pose[:3,3]),
                                              focal, near, gain], device=device)
        wp.synchronize_device(device)
        images.append(a.lerp(b.float(), wp.to_torch(gain).unsqueeze(-1)).round().byte())
    return images


def rigid_surface(self, slot, material, authored):
    from ars.world.render.deformables.sheet import open_sheet, sheet_transmission
    from .renderer import _shape_mesh
    self.rigid_sheets.pop(slot, None)
    weight = sheet_transmission(authored)
    if self.key[3] and weight and slot < len(self.shapes):
        shape = self.shapes[slot]
        if slot not in self.rigid_sheet_geometry and shape.type in ('MESH', 'CONVEX_MESH', 'PLANE'):
            points, faces, _, _ = _shape_mesh(self.shape_sources, shape, None)
            mesh = None
            if open_sheet(shape.type, points, faces):
                device = self.execution_device
                mesh = wp.Mesh(wp.array(points, dtype=wp.vec3, device=device),
                               wp.array(np.asarray(faces).flatten(), dtype=wp.int32, device=device))
            self.rigid_sheet_geometry[slot] = mesh
        mesh = self.rigid_sheet_geometry.get(slot)
        if mesh is not None:
            self.rigid_sheets[slot] = mesh, material['ior'], weight
            material = dict(material, transmission=0., double_sided=True)
    return self._surface(slot, material)

def draw_layers(self):
    images = self._draw()
    if self.thin_layers:
        from .renderer import _FAR
        # Nyx 0.1.9 ignores transmission. Blend the specular surface with a straight-through ray
        # pass for the same camera. Only the renderer's vertex copy moves, never the solver.
        xyz = wp.to_torch(self.vertices)
        for span, weight in self.thin_layers:
            front = [image.float() for image in images]
            original = xyz[span].clone()
            xyz[span] -= _FAR
            self.renderer.update()
            back = self._draw()
            xyz[span] = original
            images = [a.lerp(b.float(), weight).round().byte() for a, b in zip(front, back)]
    return images

def add_deformable(session, start, count, triangles, material):
    device = session.execution_device
    mesh = wp.Mesh(wp.zeros(count, dtype=wp.vec3, device=device),
                   wp.array(triangles.flatten(), dtype=wp.int32, device=device))
    session.sheet_meshes.append((slice(start, start+count), mesh, material['ior'], material['transmission']))
