"""Procedural tabletop geometry. Units: meters; world axes: Z up.

The static Newton Model is the sole geometry/state source. No physics loop is
created here. Nyx appearance overrides deliberately remain separate from the
project's default directionally-lit Newton RGB-D path.
"""
import numpy as np
import trimesh
import newton
from PIL import Image

def lathe(profile, segments=96):
    return trimesh.creation.revolve(np.asarray(profile, dtype=float), sections=segments)

def tube(points, radius=0.01, sections=12):
    parts = []
    for a, b in zip(points[:-1], points[1:]):
        parts.append(trimesh.creation.cylinder(radius=radius, segment=np.array([a, b]), sections=sections))
    return trimesh.util.concatenate(parts)

def smooth_tube(points, radius=0.01, sections=20):
    from scipy.interpolate import make_interp_spline
    points = np.asarray(points)
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    centers = make_interp_spline(t, points, k=3)(np.linspace(0, t[-1], 100))
    vertices = []
    for i, c in enumerate(centers):
        tangent = centers[min(i + 1, len(centers) - 1)] - centers[max(i - 1, 0)]
        tangent /= np.linalg.norm(tangent)
        x = np.cross(tangent, [0, 1, 0])
        x /= np.linalg.norm(x)
        y = np.cross(tangent, x)
        for a in np.linspace(0, 2 * np.pi, sections, endpoint=False):
            vertices.append(c + radius * (x * np.cos(a) + y * np.sin(a)))
    faces = []
    for i in range(len(centers) - 1):
        for j in range(sections):
            a = i * sections + j
            b = i * sections + (j + 1) % sections
            faces.extend([[a, b, a + sections], [b, b + sections, a + sections]])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

def leaf(origin, angle, length, width, rise):
    origin = np.asarray(origin)
    d = np.array([np.cos(angle), np.sin(angle), 0.0])
    side = np.array([-d[1], d[0], 0.0])
    vertices = []
    rows, cols = (20, 8)
    for thickness in [-0.0007, 0.0007]:
        for i in range(rows + 1):
            t = i / rows
            center = origin + d * (length * t) + np.array([0, 0, rise * np.sin(t * np.pi * 0.75) - 0.1 * length * t * t])
            w = width * np.sin(np.pi * t) ** 0.85 * 0.5
            for j in range(cols + 1):
                s = 2 * j / cols - 1
                p = center + side * (s * w) + np.array([0, 0, 0.035 * np.sin(np.pi * t) * (1 - s * s) + thickness])
                vertices.append(p)
    faces = []
    slab = (rows + 1) * (cols + 1)
    for layer in range(2):
        for i in range(rows):
            for j in range(cols):
                a = layer * slab + i * (cols + 1) + j
                b = a + cols + 1
                tri = [[a, b, a + 1], [a + 1, b, b + 1]]
                faces.extend(tri if layer else [x[::-1] for x in tri])
    boundary = list(range(cols + 1)) + [i * (cols + 1) + cols for i in range(1, rows + 1)] + [rows * (cols + 1) + j for j in range(cols - 1, -1, -1)] + [i * (cols + 1) for i in range(rows - 1, 0, -1)]
    for a, b in zip(boundary, boundary[1:] + boundary[:1]):
        faces.extend([[a, b, b + slab], [a, b + slab, a + slab]])
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

def wood_texture(path):
    rng = np.random.default_rng(23)
    h, w = (768, 1536)
    y, x = np.mgrid[:h, :w]
    x = x / w
    y = y / h
    flow = y * 92 + 1.8 * np.sin(x * 8) + 0.45 * np.sin(x * 23 + y * 9)
    grain = 0.055 * np.sin(flow * 6.283) + 0.024 * np.sin(flow * 23) + 0.016 * rng.normal(size=(h, w))
    bands = 0.035 * np.sin(y * 17) + 0.022 * np.sin(x * 1.5 + y * 7)
    c = np.stack([0.54 + grain + bands, 0.32 + 0.64 * grain + bands * 0.7, 0.16 + 0.36 * grain + bands * 0.4], axis=-1)
    Image.fromarray(np.uint8(np.clip(c, 0, 1) * 255)).save(path)

def build_scene(folder, device='cuda:0', lamp_power=90.0):
    texture = folder / 'walnut.png'
    wood_texture(texture)
    builder = newton.ModelBuilder()
    specs = {}
    names = {}
    cfg = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False, is_visible=True)

    def add(mesh, pos, name, color, rough=0.4, metal=0.0, texture=None, emission=None):
        mesh = mesh.copy()
        mesh.apply_translation(pos)
        uv = np.stack([mesh.vertices[:, 0] / 2.4 + 0.5, mesh.vertices[:, 1] / 1.2 + 0.5], axis=-1) if texture else None
        geom = newton.Mesh(mesh.vertices, mesh.faces.reshape(-1), normals=mesh.vertex_normals, uvs=uv, compute_inertia=False, color=color, roughness=rough, metallic=metal)
        idx = builder.add_shape_mesh(-1, mesh=geom, cfg=cfg, label=name, color=color)
        specs[idx] = dict(color=color, roughness=rough, metallic=metal)
        if texture:
            specs[idx]['texture'] = str(texture.as_posix())
        if emission:
            specs[idx]['emission'] = emission
        names[idx] = name
        return idx

    def box(size, pos, name, color, rough=0.4, metal=0.0, texture=None):
        return add(trimesh.creation.box(extents=size), pos, name, color, rough, metal, texture)
    walnut = (0.43, 0.23, 0.12)
    brass = (0.83, 0.54, 0.2)
    black = (0.016, 0.021, 0.025)
    cream = (0.68, 0.59, 0.45)
    box((12.0, 12.0, 0.03), (0, 0, -0.035), 'warm_stone_floor', (0.37, 0.32, 0.26), 0.85)
    box((2.35, 1.18, 0.075), (0, 0, 0.78), 'walnut_tabletop', (1.0, 1.0, 1.0), 0.32, texture=texture)
    for x in [-0.97, 0.97]:
        for y in [-0.43, 0.43]:
            box((0.055, 0.055, 0.72), (x, y, 0.38), 'graphite_table_leg', black, 0.32, 0.65)
    add(lathe([[0, 0], [0.13, 0], [0.15, 0.012], [0.15, 0.024], [0.13, 0.035], [0, 0.035]]), (-0.77, 0.17, 0.818), 'lamp_base', brass, 0.23, 1.0)
    path = [[-0.77, 0.17, 0.85], [-0.77, 0.17, 1.38], [-0.76, 0.17, 1.53], [-0.71, 0.17, 1.63], [-0.62, 0.17, 1.69], [-0.51, 0.17, 1.7], [-0.43, 0.17, 1.68]]
    add(smooth_tube(path, 0.012, 20), (0, 0, 0), 'lamp_stem', brass, 0.2, 1.0)
    shade_z = 1.47
    shade_x = -0.43
    shade_y = 0.17
    add(lathe([[0.17, 0], [0.171, 0.006], [0.075, 0.2], [0.025, 0.218], [0.024, 0.21], [0.069, 0.19], [0.162, 0.005], [0.17, 0]]), (shade_x, shade_y, shade_z), 'brass_lamp_shade', brass, 0.21, 1.0)
    bulb = trimesh.creation.icosphere(subdivisions=3, radius=0.029)
    add(bulb, (shade_x, shade_y, 1.515), 'warm_bulb', (1.0, 0.77, 0.41), 0.3, 0.0, emission=tuple(lamp_power * np.array([1.0, 0.44, 0.128])))
    add(lathe([[0, 0], [0.38, 0], [0.4, 0.012], [0.4, 0.026], [0.385, 0.032], [0.378, 0.018], [0, 0.018]]), (0.08, -0.2, 0.82), 'charcoal_tray', black, 0.34)
    for pos, radius, name, col, rough in [((-0.12, -0.18, 1.046), 0.21, 'polished_chrome', (0.86, 0.89, 0.92), 0.055), ((0.29, -0.28, 0.971), 0.135, 'satin_gold', brass, 0.18)]:
        add(trimesh.creation.uv_sphere(radius=radius, count=[48, 64]), pos, name, col, rough, 1.0)
    cup = (-0.77, -0.3, 0.827)
    add(lathe([[0, 0], [0.11, 0], [0.115, 0.009], [0.103, 0.018], [0, 0.018]]), cup, 'cup_saucer', cream, 0.25)
    add(lathe([[0, 0.019], [0.064, 0.019], [0.074, 0.04], [0.079, 0.18], [0.075, 0.187], [0.069, 0.18], [0.065, 0.045], [0, 0.033]]), cup, 'coffee_cup', cream, 0.2)
    ring = trimesh.creation.torus(major_radius=0.045, minor_radius=0.008, major_sections=48, minor_sections=12)
    ring.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    add(ring, (-0.856, -0.3, 0.94), 'cup_handle', cream, 0.25)
    add(trimesh.creation.cylinder(radius=0.069, height=0.002, sections=64), (-0.77, -0.3, 0.986), 'coffee', (0.035, 0.012, 0.004), 0.13)
    box((0.31, 0.23, 0.035), (0.2, 0.25, 0.838), 'book_pages', (0.72, 0.68, 0.56), 0.8)
    for z in [0.819, 0.858]:
        box((0.33, 0.25, 0.006), (0.2, 0.25, z), 'forest_book_cover', (0.055, 0.105, 0.09), 0.8)
    box((0.28, 0.2, 0.027), (0.17, 0.25, 0.878), 'second_book', (0.45, 0.22, 0.13), 0.8)
    plant = np.array([0.78, 0.23, 0.82])
    add(lathe([[0, 0], [0.105, 0], [0.135, 0.24], [0.137, 0.255], [0.125, 0.261], [0.119, 0.245], [0.091, 0.025], [0, 0.025]]), plant, 'fluted_terracotta', (0.34, 0.135, 0.072), 0.8)
    for k in range(48):
        a = 2 * np.pi * k / 48
        add(tube([[0.105 * np.cos(a), 0.105 * np.sin(a), 0.018], [0.132 * np.cos(a), 0.132 * np.sin(a), 0.242]], 0.0018, 6), plant, 'pot_ridge', (0.4, 0.17, 0.09), 0.8)
    add(trimesh.creation.cylinder(radius=0.119, height=0.008, sections=48), plant + [0, 0, 0.237], 'soil', (0.025, 0.016, 0.009), 1.0)
    stems = []
    leaves = [[], [], []]
    for k in range(13):
        a = k * 2.39996
        level = 0.3 + k * 0.039
        origin = plant + np.array([0.015 * np.sin(k), 0.012 * np.cos(k), level])
        tip = origin + np.array([0.055 * np.cos(a), 0.055 * np.sin(a), 0.04])
        stems.append(tube([plant + [0, 0, 0.24], origin, tip], 0.003 if k < 8 else 0.002, 8))
        leaves[k % 3].append(leaf(tip, a, 0.22 if k < 8 else 0.18, 0.11 if k < 8 else 0.095, 0.045))
    add(trimesh.util.concatenate(stems), (0, 0, 0), 'ficus_stems', (0.075, 0.115, 0.025), 0.6)
    for k, group in enumerate(leaves):
        add(trimesh.util.concatenate(group), (0, 0, 0), 'ficus_leaves_' + str(k), [(0.035, 0.16, 0.045), (0.065, 0.23, 0.064), (0.09, 0.27, 0.075)][k], 0.32)
    model = builder.finalize(device=device)
    return (model, model.state(), specs, names)
