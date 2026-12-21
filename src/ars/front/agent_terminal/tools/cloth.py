"""Cloth declarations and probe-calibrated preflight estimates (no physics imports)."""
import math
from ars.base.contracts.validate import identifier, number, object_fields, read_json, vector
from ars.base.contracts.world_frame import cloth_corner
from ..session.common import ToolError


FABRICS = {'terry': (.475, .0045), 'microfiber': (.275, .00225), 'jersey': (.17, .00085),
           'fleece': (.325, .00225), 'woven_cotton': (.175, .00055)}
# Calibrated shear (tri_ke, N/m) and bending (edge_ke, N*m) stiffness priors per fabric (cloth-grasp KES/Shirley).
FABRIC_STIFFNESS = {'terry': (158., 3e-6), 'microfiber': (100., 5e-6), 'jersey': (60., 2e-6),
                    'fleece': (120., 8e-6), 'woven_cotton': (158., 1e-5)}
DEFAULT_GRID_SPACING_M = .008      # FBA target (~15.6k verts/m^2), floored by FBA contact-row budget
DEFAULT_UIPC_SPACING_M = .006      # libuipc target (~27.8k verts/m^2, cloth-resolution study)
DEFAULT_UIPC_MAX_PARTICLES = 15000 # auto-spacing ceiling when spacing is omitted
MAX_UIPC_PARTICLES = 50000         # explicit spacing sanity ceiling
DEFAULT_POISSON = .3
UIPC_THICKNESS_EDGE_FRAC = .15     # IPC clearance bound: half-thickness r <= 0.15 * mean edge (2r + d_hat < edge)


def _default_grid_spacing(size, max_particles, target=DEFAULT_GRID_SPACING_M):
    """Smallest spacing >= ``target`` whose (ceil(w/s)+1)*(ceil(h/s)+1) fits ``max_particles``."""
    w, h = float(size[0]), float(size[1])
    s = max(target, math.sqrt((w * h) / max(1, max_particles)))
    while (math.ceil(w / s) + 1) * (math.ceil(h / s) + 1) > max_particles:
        s *= 1.02
    return round(s, 6)


def uipc_material(fabric, *, spacing, areal_density=None, thickness=None, stretch=None, bend=None,
                  shear_young=None, poisson=None):
    """Map fabric priors (FABRICS, FABRIC_STIFFNESS) to libuipc UipcCloth material fields with SI units.

    stretch [N/m] is KES 2D shear stiffness G; isotropic 2D plane-stress gives stretch_stiffness K = 2*G/(1-nu) [N/m]
    and shear_young E_s = 2*(1+nu)*G [N/m] (so mu_shear = G). bend [N*m] is flexural rigidity B; DiscreteShellBending
    uses kappa = B/2 [N*m]. Full thickness t [m] maps to one-sided half-thickness r = min(t/2, 0.15*spacing) [m].
    """
    if fabric not in FABRICS:
        raise ToolError('unknown fabric prior')
    default_density, default_thickness = FABRICS[fabric]
    default_stretch, default_bend = FABRIC_STIFFNESS[fabric]
    density = number(default_density if areal_density is None else areal_density, 'areal_density', positive=True)
    full_t = number(default_thickness if thickness is None else thickness, 'thickness', positive=True)
    nu = number(DEFAULT_POISSON if poisson is None else poisson, 'poisson', nonnegative=True)
    if nu >= .5:
        raise ToolError('cloth poisson must be below 0.5')
    g = number(default_stretch if stretch is None else stretch, 'stretch', positive=True)
    b = number(default_bend if bend is None else bend, 'bend', nonnegative=True)
    stretch_k = 2. * g / (1. - nu)
    e_shear = number(2. * (1. + nu) * g if shear_young is None else shear_young, 'shear_young', positive=True)
    half_r = min(full_t / 2., UIPC_THICKNESS_EDGE_FRAC * spacing)
    return dict(areal_density=density, thickness=half_r, stretch_stiffness=stretch_k,
                poisson=nu, shear_young=e_shear, bending=b / 2.)


def _check_fixed_evidence(root, name, fixed):
    if not fixed:
        return
    path = root / 'evidence' / f'{name}.json'
    if not path.exists():
        raise ToolError('fixed_sets require existing world-fixation evidence', 'structure')
    evidence = read_json(path).get('fixed_sets', {})
    for selection in fixed:
        proof = evidence.get(selection, {})
        if (proof.get('frame') != 'world'
                or proof.get('level') not in {'measured', 'observed', 'inferred'}
                or not proof.get('cue')):
            raise ToolError('fixed_sets require frame=world and measured/observed/inferred cue evidence for each set',
                            'structure')


def mesh_surface(path, license, assets):
    import hashlib
    import io
    import numpy as np
    import trimesh
    from ars.world.assets.shapes.shell import surface_spacing

    if path.suffix.lower() not in ('.obj', '.stl'):
        raise ToolError('cloth surface must be a staged OBJ or STL')
    with path.open('rb') as stream:
        mesh = trimesh.load(stream, file_type=path.suffix[1:].lower(), force='mesh',
                            process=path.suffix.lower() == '.stl', skip_materials=True)
    vertices = mesh.vertices - mesh.bounds.mean(axis=0)
    buf = io.BytesIO()
    np.savez_compressed(buf, vertices=vertices, faces=mesh.faces)
    data = buf.getvalue()
    sha = hashlib.sha256(data).hexdigest()
    filename = sha + '.npz'
    assets[filename] = data
    source = dict(root='surfaces', path=filename, sha256=sha, license=license)
    return source, len(vertices), len(mesh.faces), surface_spacing(vertices, mesh.faces)


def uipc_cloths(rows, root, options=None, *, staged=None, assets=None):
    """Build a SceneConfig.cloth_uipc dict and preflight report from tool cloth declarations."""
    opts = dict(options or {})
    object_fields(opts, {'colliders', 'cargo', 'elastic_loops', 'cloth_friction', 'collider_friction', 'auto_colliders', 'ground',
                         'd_hat', 'max_dt', 'tolerance', 'proxy_stiffness', 'proxy_mass',
                         'proxy_rotation_factor', 'contact_resistance'}, 'cloth_uipc')
    tolerance = opts.get('tolerance', 'tight')
    if tolerance not in ('tight', 'fast'):
        raise ToolError("cloth_uipc tolerance must be 'tight' or 'fast'")
    cloths, reports, frictions = [], [], set()
    for row in rows:
        if row.get('kind') == 'bag':
            from ars.base.contracts.scene.bags import Bag
            from ars.world.assets.shapes.bags import cut
            from ars.world.assets.shapes.shell import surface_spacing
            object_fields(row, {'name', 'kind', 'center', 'handles', 'film', 'height', 'radius', 'feed_friction'}, 'bag')
            entry = dict(row)
            entry['position'] = entry.pop('center')
            bag = Bag(**entry)
            vertices, faces, _, _, _, cord = cut(bag)
            cloths.append(entry)
            reports.append(dict(particles=len(vertices)+(cord.segments if cord else 0), triangles=len(faces),
                                spacing_m=surface_spacing(vertices, faces), radius_m=bag.thickness))
            continue
        object_fields(row, {'name', 'kind', 'center', 'position', 'size', 'cells', 'spacing', 'quaternion', 'fabric',
                            'preset', 'gsm', 'triangulation', 'plastic_bending', 'creases', 'back_color',
                            'areal_density', 'stretch', 'stretch_stiffness', 'bend', 'bending', 'shear_young', 'poisson',
                            'thickness', 'friction', 'color', 'sets', 'fixed_sets', 'surface', 'license'}, 'cloth')
        name = row['name']
        identifier(name)
        is_paper = any(k in row for k in ('preset', 'gsm', 'plastic_bending', 'creases'))
        tri = row.get('triangulation', 'alternating' if is_paper and 'surface' not in row else 'default')
        if 'surface' in row:
            if row.get('kind', 'mesh') != 'mesh' or 'spacing' in row or 'size' in row or 'cells' in row:
                raise ToolError('mesh cloth takes its size and spacing from the surface')
            source, count, triangles, measured_spacing = mesh_surface(staged(row['surface']), row['license'], assets)
            geometry = dict(surface=source)
            sets = []
        else:
            if row.get('kind', 'grid') != 'grid':
                raise ToolError('cloth kind must be grid or mesh')
            size = vector(row['size'], 2, 'cloth size', positive=True)
            if 'cells' in row and row['cells'] is not None:
                if not isinstance(row['cells'], (tuple, list)) or len(row['cells']) != 2 or any(type(v) is not int or v < 1 for v in row['cells']):
                    raise ToolError('cloth cells must be two positive integers')
                nx, ny = int(row['cells'][0]), int(row['cells'][1])
            elif 'spacing' in row and row['spacing'] is not None:
                spacing = number(row['spacing'], 'cloth spacing', positive=True)
                nx, ny = [math.ceil(v / spacing) for v in size]
            else:
                budget = max(16, DEFAULT_UIPC_MAX_PARTICLES // max(1, len(rows)))
                spacing = _default_grid_spacing(size, budget, target=DEFAULT_UIPC_SPACING_M)
                nx, ny = [math.ceil(v / spacing) for v in size]
            base_count = (nx + 1) * (ny + 1)
            count = base_count + (nx * ny if tri == 'union_jack' else 0)
            triangles = (4 if tri == 'union_jack' else 2) * nx * ny
            measured_spacing = max(size[0] / nx, size[1] / ny)
            geometry = dict(size=list(size), cells=[nx, ny])
            if tri != 'default':
                geometry['triangulation'] = tri
            sets = [dict(name=n, indices=[i]) for n, i in [('c00', 0), ('c10', nx), ('c01', ny * (nx + 1)), ('c11', base_count - 1)]]
        q = vector(row.get('quaternion', [0, 0, 0, 1]), 4, 'cloth quaternion')
        if 'position' in row and row['position'] is not None:
            pos = list(vector(row['position'], 3, 'cloth position'))
        else:
            center = vector(row['center'], 3, 'cloth center')
            pos = list(center) if 'surface' in row else cloth_corner(center, size, q)
        if is_paper:
            from dataclasses import asdict
            from ars.base.contracts.scene.cloth_uipc import UipcCloth
            raw_paper = {k: row[k] for k in ('preset', 'gsm', 'areal_density', 'stretch_stiffness', 'poisson',
                                             'shear_young', 'bending', 'thickness', 'plastic_bending', 'creases') if k in row}
            if 'stretch' in row and 'stretch_stiffness' not in raw_paper:
                raw_paper['stretch_stiffness'] = row['stretch']
            if 'bend' in row and 'bending' not in raw_paper:
                raw_paper['bending'] = row['bend']
            parsed_paper = UipcCloth.from_dict(dict(name=name, position=pos, quaternion=list(q), **geometry, **raw_paper))
            mat = dict(areal_density=parsed_paper.areal_density, stretch_stiffness=parsed_paper.stretch_stiffness,
                       poisson=parsed_paper.poisson, shear_young=parsed_paper.shear_young,
                       bending=parsed_paper.bending, thickness=parsed_paper.thickness or min(1e-3, .15 * measured_spacing))
            if parsed_paper.plastic_bending is not None:
                mat['plastic_bending'] = asdict(parsed_paper.plastic_bending)
            if parsed_paper.creases:
                mat['creases'] = [asdict(c) for c in parsed_paper.creases]
        else:
            fabric = row.get('fabric', 'microfiber')
            mat = uipc_material(fabric, spacing=measured_spacing,
                                areal_density=row.get('areal_density'), thickness=row.get('thickness'),
                                stretch=row.get('stretch', row.get('stretch_stiffness')),
                                bend=row.get('bend', row.get('bending')),
                                shear_young=row.get('shear_young'), poisson=row.get('poisson'))
        if 'friction' in row and row['friction'] is not None:
            frictions.add(number(row['friction'], 'friction', nonnegative=True))
        sets += row.get('sets', [])
        fixed = list(row.get('fixed_sets', []))
        _check_fixed_evidence(root, name, fixed)
        if 'all' in fixed and all(s.get('name') != 'all' for s in sets):
            sets.append(dict(name='all', indices=list(range(count))))
        entry = dict(name=name, position=pos, **geometry, quaternion=list(q), **mat, sets=sets, fixed_sets=fixed)
        if row.get('color') is not None:
            entry['color'] = list(vector(row['color'], 3, 'color'))
        if row.get('back_color') is not None:
            entry['back_color'] = list(vector(row['back_color'], 3, 'back_color'))
        cloths.append(entry)
        reports.append(dict(particles=count, triangles=triangles, spacing_m=measured_spacing, radius_m=mat['thickness']))
    for loop in opts.get('elastic_loops', ()):
        from ars.base.contracts.scene.elastic_loop import ElasticLoop
        spec = ElasticLoop(**loop)
        points = spec.nodes
        spacing = sum(math.dist(a, b) for a, b in zip(points, points[1:] + points[:1])) / len(points)
        reports.append(dict(particles=len(points), triangles=0, spacing_m=spacing, radius_m=spec.radius))
    if len(frictions) > 1 and ('cloth_friction' not in opts or 'collider_friction' not in opts):
        raise ToolError('cloth friction values must agree (or override cloth_friction/collider_friction in cloth_uipc)')
    particles = sum(r['particles'] for r in reports)
    if particles > MAX_UIPC_PARTICLES:
        raise ToolError(f'cloth_uipc vertex count {particles} exceeds limit {MAX_UIPC_PARTICLES}; use a coarser spacing', 'debug')
    default_friction = next(iter(frictions), .5)
    opts.setdefault('cloth_friction', default_friction)
    opts.setdefault('collider_friction', default_friction)
    opts.setdefault('tolerance', tolerance)
    opts.setdefault('auto_colliders', True)
    uipc_cfg = dict(cloths=cloths, **opts)
    # Measured RTX PRO 5000 scaling: ~47/71 ms @ 2.5k, ~53/110 ms @ 5.9k, ~72 ms fast @ 8.3k.
    step_ms = (35. + .013 * particles) if tolerance == 'tight' else (32. + .0045 * particles)
    estimate = dict(step_ms=round(step_ms, 1), tolerance=tolerance, device='cuda')
    report = dict(backend='uipc', particles=particles, triangles=sum(r['triangles'] for r in reports),
                  spacing_m=[r['spacing_m'] for r in reports], radius_m=[r['radius_m'] for r in reports],
                  pads=[], estimate=estimate)
    return uipc_cfg, report


def grid_cloths(rows, root, fba, self_contact, *, staged=None, assets=None):
    cloths, reports, friction = [], [], set()
    for row in rows:
        object_fields(row, {'name','kind','center','size','spacing','quaternion','fabric','areal_density','stretch',
                           'bend','thickness','friction','sets','fixed_sets','surface','license'}, 'cloth')
        name = row['name']; identifier(name)
        if 'surface' in row:
            if row.get('kind', 'mesh') != 'mesh' or 'spacing' in row or 'size' in row:
                raise ToolError('mesh cloth takes its size and spacing from the surface')
            source, count, triangles, spacing = mesh_surface(staged(row['surface']), row['license'], assets)
            geometry = dict(surface=source)
            measured_spacing = spacing
            sets = []
        else:
            if row.get('kind') != 'grid':raise ToolError('cloth kind must be grid or mesh')
            size = vector(row['size'], 2, 'cloth size', positive=True)
            if 'spacing' in row and row['spacing'] is not None:
                spacing = number(row['spacing'], 'cloth spacing', positive=True)
            else:
                budget_particles = max(16, int(5150 / (2.07 if self_contact else 1.037)) // max(1, len(rows)))
                spacing = _default_grid_spacing(size, budget_particles)
            nx, ny = [math.ceil(v/spacing) for v in size]
            count, triangles = (nx+1)*(ny+1), 2*nx*ny
            measured_spacing = max(size[0]/nx,size[1]/ny)
            geometry = dict(size=list(size), cells=[nx,ny])
            sets = [dict(name=n, indices=[i]) for n, i in [('c00',0),('c10',nx),('c01',ny*(nx+1)),('c11',count-1)]]
        center = vector(row['center'], 3, 'cloth center')
        q = vector(row.get('quaternion', [0,0,0,1]), 4, 'cloth quaternion')
        fabric = row.get('fabric', 'microfiber')
        if fabric not in FABRICS:raise ToolError('unknown fabric prior')
        density, thickness = FABRICS[fabric]
        default_stretch, default_bend = FABRIC_STIFFNESS[fabric]
        density = number(row.get('areal_density', density), 'areal_density', positive=True)
        thickness = number(row.get('thickness', thickness), 'thickness', positive=True)
        stretch = number(row.get('stretch', default_stretch), 'stretch', nonnegative=True)
        bend = number(row.get('bend', default_bend), 'bend', nonnegative=True)
        friction.add(number(row.get('friction', .5), 'friction', nonnegative=True))
        radius = max(thickness/2, (.25 if fba.get('face_contacts') else .4)*spacing)
        sets += row.get('sets', [])
        fixed = row.get('fixed_sets', [])
        _check_fixed_evidence(root, name, fixed)
        cloths.append(dict(name=name, position=list(center) if 'surface' in row else cloth_corner(center,size,q), **geometry, quaternion=list(q),
                           areal_density=density, particle_radius=radius, tri_ke=stretch, tri_ka=2*stretch, tri_kd=0.,
                           edge_ke=bend, edge_kd=0., sets=sets, fixed_sets=fixed))
        reports.append(dict(particles=count, triangles=triangles, spacing_m=measured_spacing, radius_m=radius))
    if len(friction)>1:raise ToolError('FBA uses global soft_contact.friction; cloth friction values must agree')
    particles = sum(r['particles'] for r in reports)
    # Dense full-Schur probe: 1,250 rows -> 92 ms / 1 GB; 5,173 -> 1,151 ms / 4.5 GB on a reference GPU.
    rows_est = math.ceil(particles*(2.07 if self_contact else 1.037))
    exponent = math.log(1151/92)/math.log(5173/1250)
    step_ms = 92*(rows_est/1250)**exponent
    memory = 1e9+3.5e9*(rows_est**2-1250**2)/(5173**2-1250**2)
    if fba.get('nsn_sparse_storage', False):step_ms *= 774/1151; memory *= 5.3/4.5
    estimate = dict(contact_rows=rows_est, step_ms=step_ms, memory_bytes=math.ceil(memory))
    if rows_est>5250 or memory>fba['memory_budget_bytes']:
        raise ToolError(f'cloth estimate exceeds probe/budget: {estimate}; reduce size or use a coarser grid within pad resolution; local refine is S1', 'debug')
    for cloth, row in zip(cloths,reports):cloth['sets'].append(dict(name='all',indices=list(range(row['particles']))))
    report = dict(backend='fba', particles=particles, triangles=sum(r['triangles'] for r in reports),
                  spacing_m=[r['spacing_m'] for r in reports], radius_m=[r['radius_m'] for r in reports], pads=[], estimate=estimate)
    return cloths, report, next(iter(friction), None)

